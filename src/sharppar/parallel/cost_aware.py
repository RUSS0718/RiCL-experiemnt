"""Causal K4 cost-aware continuation (S+C), B2 learners, and lossless S_Odd8 certificate.

All feature extractors strip labels and suffix traces via ``sanitize_prefix_traces``
before inspecting any state. Learners operate strictly with ``numpy`` Newton-IRLS
using group-disjoint (``question_group_id``) cross-fitting inside the calibration split.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .baselines_p1 import _SubmissionGrader, evaluate_policy_grid_p0, precompute_prefix_grid_states
from .certification import LTT_DELTA, calibrate_ltt_arm_p0
from .policy_engine import (
    PRUNE_EPS,
    STABLE_GAP_EPS,
    PrefixState,
    _cluster_prefix_causal,
    _is_truncated_row,
    build_prefix_state,
    sanitize_prefix_traces,
)

K4_FEATURE_NAMES: tuple[str, ...] = (
    "w1",
    "w2",
    "sum_w",
    "lead_gap",
    "lead_share",
    "n_valid",
    "n_trunc",
    "n_clusters",
    "k2_het_agree",
    "leader_cross_family",
    "leader_count",
    "log_cum_tokens",
    "mean_valid_w",
    "max_trace_tokens_ratio",
)

DIFFICULTY_FEATURE_NAMES: tuple[str, ...] = (
    "numeric_diff",
    "has_numeric_diff",
    "is_beyondaime",
    "is_omni",
    "is_deepmath",
    "is_aime_hmmt_cmimc",
)

_DIFF_NUM_RE = re.compile(r"(?:^|_)(?:d|diff_)(\d+(?:\.\d+)?)(?:$|_)")


@dataclass(frozen=True)
class FeatureStandardizer:
    """Column-wise z-score scaler fit strictly on training folds."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x_mat: np.ndarray) -> FeatureStandardizer:
        arr = np.asarray(x_mat, dtype=np.float64)
        mu = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        return cls(mean=mu, scale=sd)

    def transform(self, x_mat: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_mat, dtype=np.float64)
        return (arr - self.mean) / self.scale


def _expand_basis(x_scaled: np.ndarray, basis: str) -> np.ndarray:
    """Expand standardized features into ``linear`` or ``poly2`` feature space."""
    if basis == "linear":
        return x_scaled
    if basis == "poly2":
        n, d = x_scaled.shape
        cols = [x_scaled, x_scaled**2]
        for i in range(d):
            for j in range(i + 1, d):
                cols.append((x_scaled[:, i] * x_scaled[:, j])[:, None])
        return np.hstack(cols) if n > 0 else np.empty((0, d * 2 + (d * (d - 1)) // 2), dtype=np.float64)
    raise ValueError(f"Unsupported basis={basis!r}; expected 'linear' or 'poly2'")


@dataclass(frozen=True)
class LogisticModel:
    """Fitted L2-regularized binary logistic regression model."""

    scaler: FeatureStandardizer
    basis: str
    weights: np.ndarray
    bias: float
    const_prob: float | None = None


@dataclass(frozen=True)
class HuberLinearModel:
    """Fitted L2-regularized Huber linear regression model."""

    scaler: FeatureStandardizer
    basis: str
    weights: np.ndarray
    bias: float
    smearing: float = 1.0
    log1p_target: bool = False


@dataclass(frozen=True)
class SCPluginModel:
    """Separate outcome models for ``Continue vs Reject`` or ternary counterfactuals at K=4."""

    y_pos_model: LogisticModel
    y_neg_model: LogisticModel | None
    w_pos_model: LogisticModel
    w_neg_model: LogisticModel | None
    a_model: LogisticModel
    a_neg_model: LogisticModel | None
    tok_model: HuberLinearModel
    full_k8_mean_tok: float


def extract_k4_causal_features(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    *,
    horizon: int = 8,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
) -> dict[str, float]:
    """Extract 14 strictly causal K=4 features after stripping truth labels and suffixes."""
    san = sanitize_prefix_traces(traces, 4)
    st4 = build_prefix_state(
        san,
        weights[:4],
        horizon=horizon,
        k=4,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
    )
    canons4 = _cluster_prefix_causal(san, cluster_mode=cluster_mode, angle_mode=angle_mode)

    w1 = float(st4.w1)
    w2 = float(st4.w2)
    sum_w = float(sum(m for _, m in st4.masses))
    lead_gap = float(w1 - w2)
    lead_share = float(w1 / max(1e-6, sum_w))
    n_valid = float(sum(1 for v in st4.valid_mask if v))
    n_trunc = float(sum(1 for t in san if _is_truncated_row(t) or t.get("skip_prm")))
    n_clusters = float(len(st4.masses))
    k2_het = 1.0 if st4.k2_het_agree else 0.0

    leader_idxs = (
        [i for i in range(4) if st4.valid_mask[i] and canons4[i] == st4.leader]
        if st4.leader is not None
        else []
    )
    leader_count = float(len(leader_idxs))
    leader_fams = {st4.family_tags[i] for i in leader_idxs if st4.family_tags[i]}
    leader_cross_family = 1.0 if len(leader_fams) >= 2 else 0.0

    toks4 = [max(0.0, float(t.get("total_tokens", 0) or 0.0)) for t in san]
    cum_tok = float(st4.cum_tokens)
    log_cum_tokens = float(math.log1p(max(0.0, cum_tok)))
    mean_valid_w = float(sum_w / max(1.0, n_valid))
    max_trace_tokens_ratio = float(max(toks4) / max(1.0, cum_tok))

    return {
        "w1": w1,
        "w2": w2,
        "sum_w": sum_w,
        "lead_gap": lead_gap,
        "lead_share": lead_share,
        "n_valid": n_valid,
        "n_trunc": n_trunc,
        "n_clusters": n_clusters,
        "k2_het_agree": k2_het,
        "leader_cross_family": leader_cross_family,
        "leader_count": leader_count,
        "log_cum_tokens": log_cum_tokens,
        "mean_valid_w": mean_valid_w,
        "max_trace_tokens_ratio": max_trace_tokens_ratio,
    }


def extract_difficulty_features(trace_0: Mapping[str, Any]) -> dict[str, float]:
    """Extract strictly pre-inference problem difficulty metadata features."""
    dtag = str(trace_0.get("difficulty_tag") or "").strip().lower()
    src = str(trace_0.get("source") or "").strip().lower()
    m = _DIFF_NUM_RE.search(dtag)
    if m is not None:
        num_diff = float(m.group(1))
        has_num = 1.0
    else:
        num_diff = 7.0
        has_num = 0.0
    is_beyond = 1.0 if ("beyondaime" in dtag or "beyondaime" in src) else 0.0
    is_omni = 1.0 if ("omni" in dtag or "omni" in src) else 0.0
    is_deep = 1.0 if ("deepmath" in dtag or "deepmath" in src) else 0.0
    is_comp = 1.0 if any(tok in dtag or tok in src for tok in ("aime_20", "hmmt", "cmimc", "algebra", "number theory", "combinatorics", "geometry")) else 0.0
    return {
        "numeric_diff": num_diff,
        "has_numeric_diff": has_num,
        "is_beyondaime": is_beyond,
        "is_omni": is_omni,
        "is_deepmath": is_deep,
        "is_aime_hmmt_cmimc": is_comp,
    }


def extract_k4_feature_matrix(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    *,
    horizon: int = 8,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
) -> np.ndarray:
    """Build deterministic ``(N, len(K4_FEATURE_NAMES))`` matrix of causal K=4 features."""
    rows = []
    for seq, ws in zip(paths, scores_list, strict=True):
        fdict = extract_k4_causal_features(
            seq, ws, horizon=horizon, cluster_mode=cluster_mode, angle_mode=angle_mode
        )
        rows.append([fdict[nm] for nm in K4_FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)


def extract_difficulty_feature_matrix(
    paths: Sequence[Sequence[Mapping[str, Any]]],
) -> np.ndarray:
    """Build deterministic ``(N, len(DIFFICULTY_FEATURE_NAMES))`` pre-inference matrix."""
    rows = []
    for seq in paths:
        fdict = extract_difficulty_features(seq[0])
        rows.append([fdict[nm] for nm in DIFFICULTY_FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)


def fit_l2_logistic(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    l2_reg: float = 1.0,
    basis: str = "linear",
) -> LogisticModel:
    """Fit L2-regularized binary logistic regression via exact damped Newton-IRLS."""
    x_arr = np.asarray(x_mat, dtype=np.float64)
    y_arr = np.asarray(y_vec, dtype=np.float64)
    scaler = FeatureStandardizer.fit(x_arr)
    z_mat = _expand_basis(scaler.transform(x_arr), basis)
    n, d = z_mat.shape

    y_mean = float(np.mean(y_arr)) if n > 0 else 0.5
    if n < 2 or float(np.min(y_arr)) == float(np.max(y_arr)):
        return LogisticModel(
            scaler=scaler,
            basis=basis,
            weights=np.zeros(d, dtype=np.float64),
            bias=0.0,
            const_prob=y_mean,
        )

    z1 = np.hstack([z_mat, np.ones((n, 1), dtype=np.float64)])
    reg_vec = np.full(d + 1, float(l2_reg) / float(n), dtype=np.float64)
    reg_vec[-1] = 0.0
    hess_reg = np.diag(reg_vec + 1e-8)

    def _eval_obj(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        eta = np.clip(z1 @ th, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-eta))
        loss = float(np.mean(np.logaddexp(0.0, eta) - y_arr * eta) + 0.5 * np.dot(reg_vec, th * th))
        grad = (z1.T @ (probs - y_arr)) / float(n) + reg_vec * th
        return loss, probs, grad

    theta = np.zeros(d + 1, dtype=np.float64)
    p0 = max(1e-4, min(1.0 - 1e-4, y_mean))
    theta[-1] = math.log(p0 / (1.0 - p0))

    for _ in range(20):
        loss_cur, probs, grad = _eval_obj(theta)
        w_n = np.maximum(1e-6, probs * (1.0 - probs))
        hess = ((z1.T * w_n) @ z1) / float(n) + hess_reg
        step = np.linalg.solve(hess, grad)
        accepted_lr = 0.0
        for lr in (1.0, 0.5, 0.25, 0.125):
            cand = theta - lr * step
            if _eval_obj(cand)[0] <= loss_cur + 1e-12:
                theta = cand
                accepted_lr = lr
                break
        if accepted_lr == 0.0 or float(np.max(np.abs(accepted_lr * step))) < 1e-7:
            break

    return LogisticModel(
        scaler=scaler,
        basis=basis,
        weights=np.asarray(theta[:-1], dtype=np.float64),
        bias=float(theta[-1]),
        const_prob=None,
    )


def predict_proba_logistic(model: LogisticModel, x_mat: np.ndarray) -> np.ndarray:
    """Predict ``P(Y=1 | X)`` from a fitted ``LogisticModel``."""
    x_arr = np.asarray(x_mat, dtype=np.float64)
    if model.const_prob is not None:
        return np.full(x_arr.shape[0], float(model.const_prob), dtype=np.float64)
    z_mat = _expand_basis(model.scaler.transform(x_arr), model.basis)
    logits = np.clip(z_mat @ model.weights + model.bias, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def fit_l2_huber(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    l2_reg: float = 1.0,
    delta: float = 1.35,
    basis: str = "linear",
    log1p_target: bool = False,
) -> HuberLinearModel:
    """Fit L2-regularized Huber regression via exact NumPy IRLS."""
    x_arr = np.asarray(x_mat, dtype=np.float64)
    y_raw = np.asarray(y_vec, dtype=np.float64)
    y_arr = np.log1p(np.maximum(0.0, y_raw)) if log1p_target else y_raw
    scaler = FeatureStandardizer.fit(x_arr)
    z_mat = _expand_basis(scaler.transform(x_arr), basis)
    n, d = z_mat.shape

    if n < 2 or float(np.std(y_arr)) < 1e-12:
        return HuberLinearModel(
            scaler=scaler,
            basis=basis,
            weights=np.zeros(d, dtype=np.float64),
            bias=float(np.mean(y_arr)) if n > 0 else 0.0,
            smearing=1.0,
            log1p_target=log1p_target,
        )

    scale_y = max(1e-6, float(np.std(y_arr)))
    eff_delta = float(delta) * scale_y
    z1 = np.hstack([z_mat, np.ones((n, 1), dtype=np.float64)])
    pen = np.full(d + 1, float(l2_reg), dtype=np.float64)
    pen[-1] = 1e-10
    pen_diag = np.diag(pen)

    theta = np.linalg.solve(z1.T @ z1 + pen_diag, z1.T @ y_arr)
    for _ in range(25):
        r = z1 @ theta - y_arr
        abs_r = np.abs(r)
        w_irls = np.where(abs_r <= eff_delta, 1.0, eff_delta / np.maximum(abs_r, 1e-12))
        theta_new = np.linalg.solve((z1.T * w_irls) @ z1 + pen_diag, z1.T @ (w_irls * y_arr))
        if float(np.max(np.abs(theta_new - theta))) < 1e-7:
            theta = theta_new
            break
        theta = theta_new

    w_hat = np.asarray(theta[:-1], dtype=np.float64)
    b_hat = float(theta[-1])

    smearing = 1.0
    if log1p_target:
        resid = y_arr - (z_mat @ w_hat + b_hat)
        smear_raw = float(np.mean(np.exp(np.clip(resid, -5.0, 5.0))))
        smearing = max(0.5, min(5.0, smear_raw))

    return HuberLinearModel(
        scaler=scaler,
        basis=basis,
        weights=w_hat,
        bias=b_hat,
        smearing=smearing,
        log1p_target=log1p_target,
    )


def predict_linear(model: HuberLinearModel, x_mat: np.ndarray) -> np.ndarray:
    """Predict response (inverting ``log1p`` with Duan smearing when enabled)."""
    z_mat = _expand_basis(model.scaler.transform(x_mat), model.basis)
    raw = z_mat @ model.weights + model.bias
    if model.log1p_target:
        return np.maximum(0.0, np.expm1(np.clip(raw, -5.0, 20.0)) * float(model.smearing))
    return raw


def fit_sc_plugin_model(
    x_mat: np.ndarray,
    dy: np.ndarray,
    dw: np.ndarray,
    da: np.ndarray,
    dtok: np.ndarray,
    full_k8_mean_tok: float,
    *,
    l2_reg: float = 1.0,
    basis: str = "linear",
) -> SCPluginModel:
    """Fit separate regression models for ``(ΔY, ΔW, ΔA, Δtok)`` on training samples."""
    dy_arr = np.asarray(dy, dtype=np.float64)
    dw_arr = np.asarray(dw, dtype=np.float64)
    da_arr = np.asarray(da, dtype=np.float64)
    dtok_arr = np.asarray(dtok, dtype=np.float64)

    y_pos = fit_l2_logistic(x_mat, (dy_arr > 0.5).astype(np.float64), l2_reg=l2_reg, basis=basis)
    y_neg = (
        fit_l2_logistic(x_mat, (dy_arr < -0.5).astype(np.float64), l2_reg=l2_reg, basis=basis)
        if np.any(dy_arr < -0.5)
        else None
    )
    w_pos = fit_l2_logistic(x_mat, (dw_arr > 0.5).astype(np.float64), l2_reg=l2_reg, basis=basis)
    w_neg = (
        fit_l2_logistic(x_mat, (dw_arr < -0.5).astype(np.float64), l2_reg=l2_reg, basis=basis)
        if np.any(dw_arr < -0.5)
        else None
    )
    a_mod = fit_l2_logistic(x_mat, (da_arr > 0.5).astype(np.float64), l2_reg=l2_reg, basis=basis)
    a_neg = (
        fit_l2_logistic(x_mat, (da_arr < -0.5).astype(np.float64), l2_reg=l2_reg, basis=basis)
        if np.any(da_arr < -0.5)
        else None
    )
    tok_mod = fit_l2_huber(
        x_mat,
        np.maximum(0.0, dtok_arr),
        l2_reg=l2_reg,
        delta=1.35,
        basis=basis,
        log1p_target=True,
    )
    return SCPluginModel(
        y_pos_model=y_pos,
        y_neg_model=y_neg,
        w_pos_model=w_pos,
        w_neg_model=w_neg,
        a_model=a_mod,
        a_neg_model=a_neg,
        tok_model=tok_mod,
        full_k8_mean_tok=max(1.0, float(full_k8_mean_tok)),
    )


def score_sc_net_utility(
    model: SCPluginModel,
    x_mat: np.ndarray,
    *,
    alpha: float = 0.15,
    lam: float = 1.0,
    mu: float = 0.05,
) -> np.ndarray:
    """Compute ``E[ΔY|h4] - lam*(E[ΔW|h4] - alpha*E[ΔA|h4]) - mu*(E[Δtok|h4]/full_k8_tok)``."""
    e_dy = predict_proba_logistic(model.y_pos_model, x_mat)
    if model.y_neg_model is not None:
        e_dy = e_dy - predict_proba_logistic(model.y_neg_model, x_mat)
    e_dw = predict_proba_logistic(model.w_pos_model, x_mat)
    if model.w_neg_model is not None:
        e_dw = e_dw - predict_proba_logistic(model.w_neg_model, x_mat)
    e_da = predict_proba_logistic(model.a_model, x_mat)
    if model.a_neg_model is not None:
        e_da = e_da - predict_proba_logistic(model.a_neg_model, x_mat)
    e_dtok = predict_linear(model.tok_model, x_mat)
    return e_dy - float(lam) * (e_dw - float(alpha) * e_da) - float(mu) * (e_dtok / float(model.full_k8_mean_tok))


def evaluate_s_plus_c_from_k4_reject_mask(
    base_s_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    k4_reject_mask: np.ndarray,
    *,
    st4_cost_vec: np.ndarray | None = None,
    policy_name: str = "S+C",
) -> dict[str, Any]:
    """Apply an active-only K=4 early-reject mask on top of baseline ``S`` tensors."""
    acc = np.asarray(base_s_arm["acc"], dtype=bool).copy()
    corr = np.asarray(base_s_arm["corr"], dtype=bool).copy()
    tok = np.asarray(base_s_arm["tok"], dtype=np.float64).copy()
    exit_k = np.asarray(base_s_arm["exit_k"], dtype=np.int32).copy()
    ans = [list(row) for row in base_s_arm["ans"]]
    cost = np.asarray(base_s_arm["cost"], dtype=np.float64).copy() if "cost" in base_s_arm else None

    rej = np.asarray(k4_reject_mask, dtype=bool)
    if rej.shape != acc.shape:
        raise ValueError(f"k4_reject_mask shape {rej.shape} != arm shape {acc.shape}")

    active_k4 = exit_k > 4
    if np.any(rej & (~active_k4)):
        raise ValueError("S+C K4 reject mask must only activate on paths where S has exit_k > 4")

    orig_corr_rej = int(np.sum(rej & acc & corr))
    orig_wrong_rej = int(np.sum(rej & acc & (~corr)))
    orig_tok_vec = tok.copy()

    acc[rej] = False
    corr[rej] = False
    exit_k[rej] = 4
    tok_bcast = np.broadcast_to(np.asarray(st4_tok_vec, dtype=np.float64)[None, :], tok.shape)
    tok[rej] = tok_bcast[rej]
    if cost is not None and st4_cost_vec is not None:
        cost_bcast = np.broadcast_to(np.asarray(st4_cost_vec, dtype=np.float64)[None, :], cost.shape)
        cost[rej] = cost_bcast[rej]

    t_n, p_n = acc.shape
    for t_i in range(t_n):
        for p_i in range(p_n):
            if rej[t_i, p_i]:
                ans[t_i][p_i] = None

    return {
        "policy": policy_name,
        "acc": acc,
        "corr": corr,
        "tok": tok,
        "exit_k": exit_k,
        "ans": ans,
        **({"cost": cost} if cost is not None else {}),
        "diagnostics": {
            "n_k4_active": int(np.sum(active_k4)),
            "n_k4_early_rejected": int(np.sum(rej)),
            "n_false_reject_correct": orig_corr_rej,
            "n_saved_wrong": orig_wrong_rej,
            "saved_tokens_total": float(np.sum(orig_tok_vec[rej] - tok[rej])),
        },
    }


def evaluate_odd_layer_certificate_for_s_p0(
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores_list: Sequence[Sequence[float]],
    taus: Sequence[float],
    *,
    horizon: int = 8,
    even_checkpoints: tuple[int, ...] = (2, 4, 6, 8),
    odd_checkpoints: tuple[int, ...] = (3, 5, 7),
    het_tier1_agree: bool = True,
    shrink_m: float = 1.0,
    gap_eps: float = STABLE_GAP_EPS,
    prune_eps: float = PRUNE_EPS,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    pids: Sequence[str] | None = None,
    refs: Sequence[str | None] | None = None,
    needs_audit_policy: str = "keep_orig",
    trace_cost_fn: Callable[[Mapping[str, Any]], float] | None = None,
    base_s_arm: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Lossless odd-checkpoint serialized early-exit certificate for ``S`` (``S_Odd8``).

    At odd checkpoint ``k_odd < horizon`` when even ``S`` has not yet decided by ``k_odd - 1``:
      - Early reject iff ``(w1 + horizon - k_odd) / (horizon + shrink_m) < tau - prune_eps``.
      - Early accept at ``k_odd`` preceding non-terminal ``k_even = k_odd + 1 < horizon`` iff
        ``leader is not None`` AND ``w1 - w2 > 2.0 + 2 * gap_eps + 1e-12`` AND
        ``w1 / (k_odd + 2 + shrink_m) >= tau``.
      - Early accept at ``k_odd == horizon - 1`` preceding terminal ``horizon`` iff
        ``leader is not None`` AND ``w1 - w2 > 1.0 + 2 * gap_eps + 1e-12`` AND
        ``w1 / (horizon + shrink_m) >= tau``.
    Asserts ``0`` ``(accepted, canonical_answer, correct)`` mismatches against even-checkpoint ``S``.
    """
    base_s = (
        dict(base_s_arm)
        if base_s_arm is not None
        else evaluate_policy_grid_p0(
            paths,
            scores_list,
            even_checkpoints,
            horizon,
            taus,
            "S",
            het_tier1_agree=het_tier1_agree,
            shrink_m=shrink_m,
            gap_eps=gap_eps,
            prune_eps=prune_eps,
            cluster_mode=cluster_mode,
            angle_mode=angle_mode,
            pids=pids,
            refs=refs,
            needs_audit_policy=needs_audit_policy,
            trace_cost_fn=trace_cost_fn,
        )
    )
    odd_pre = precompute_prefix_grid_states(
        paths,
        scores_list,
        odd_checkpoints,
        horizon,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        trace_cost_fn=trace_cost_fn,
    )
    odd_states: list[dict[int, PrefixState]] = odd_pre["states_by_prob"]
    canons_by_prob: list[list[str | None]] = odd_pre["canons_by_prob"]
    grader = _SubmissionGrader(
        paths,
        canons_by_prob,
        pids=pids,
        refs=refs,
        cluster_mode=cluster_mode,
        angle_mode=angle_mode,
        needs_audit_policy=needs_audit_policy,
    )

    s_acc = np.asarray(base_s["acc"], dtype=bool)
    s_corr = np.asarray(base_s["corr"], dtype=bool)
    s_tok = np.asarray(base_s["tok"], dtype=np.float64)
    s_exit = np.asarray(base_s["exit_k"], dtype=np.int32)
    s_ans = base_s["ans"]

    n_tau, n_prob = s_acc.shape
    odd_acc = s_acc.copy()
    odd_corr = s_corr.copy()
    odd_tok = s_tok.copy()
    odd_exit = s_exit.copy()
    odd_ans: list[list[str | None]] = [list(row) for row in s_ans]
    odd_cost = np.asarray(base_s["cost"], dtype=np.float64).copy() if "cost" in base_s else None

    odd_accept_mask = np.zeros((n_tau, n_prob), dtype=bool)
    odd_reject_mask = np.zeros((n_tau, n_prob), dtype=bool)
    h_denom = float(horizon) + float(shrink_m)
    gap_guard = 2.0 * float(gap_eps) + 1e-12

    for t_i, tau_val in enumerate(taus):
        tau = float(tau_val)
        for p_i in range(n_prob):
            orig_k = int(s_exit[t_i, p_i])
            st_map = odd_states[p_i]
            for k_odd in odd_checkpoints:
                if orig_k <= k_odd:
                    break
                st = st_map[k_odd]
                if k_odd + 1 == horizon:
                    need_gap = 1.0 + gap_guard
                    eff_denom = h_denom
                else:
                    need_gap = 2.0 + gap_guard
                    eff_denom = float(k_odd + 2) + float(shrink_m)

                can_acc = bool(
                    st.leader is not None
                    and (st.w1 - st.w2) > need_gap
                    and (st.w1 / eff_denom) >= tau
                )
                can_rej = bool(((st.w1 + float(horizon - k_odd)) / h_denom) < (tau - float(prune_eps)))
                if can_acc and can_rej:
                    raise AssertionError(
                        f"S_Odd8 certificate contradiction at k={k_odd}, tau={tau}, p_i={p_i}"
                    )
                if not (can_acc or can_rej):
                    continue

                new_acc = can_acc
                new_ans = st.leader if can_acc else None
                new_corr = grader.is_correct(p_i, new_ans, k_odd) if new_acc else False
                if (new_acc, new_ans, new_corr) != (
                    bool(s_acc[t_i, p_i]),
                    s_ans[t_i][p_i],
                    bool(s_corr[t_i, p_i]),
                ):
                    raise AssertionError(
                        f"S_Odd8 invariance violation at k={k_odd}, tau={tau}, p_i={p_i}: "
                        f"odd={(new_acc, new_ans, new_corr)} != even={(bool(s_acc[t_i, p_i]), s_ans[t_i][p_i], bool(s_corr[t_i, p_i]))}"
                    )
                if float(st.cum_tokens) > float(s_tok[t_i, p_i]) + 1e-12:
                    raise AssertionError(f"S_Odd8 increased tokens at k={k_odd}, p_i={p_i}")

                odd_exit[t_i, p_i] = int(k_odd)
                odd_tok[t_i, p_i] = float(st.cum_tokens)
                odd_acc[t_i, p_i] = new_acc
                odd_corr[t_i, p_i] = new_corr
                odd_ans[t_i][p_i] = new_ans
                if odd_cost is not None:
                    odd_cost[t_i, p_i] = float(st.cum_usd)
                if can_acc:
                    odd_accept_mask[t_i, p_i] = True
                else:
                    odd_reject_mask[t_i, p_i] = True
                break

    fired_mask = odd_accept_mask | odd_reject_mask
    return {
        "policy": "S_Odd8",
        "acc": odd_acc,
        "corr": odd_corr,
        "tok": odd_tok,
        "exit_k": odd_exit,
        "ans": odd_ans,
        **({"cost": odd_cost} if odd_cost is not None else {}),
        "base_s": base_s,
        "odd_accept_mask": odd_accept_mask,
        "odd_reject_mask": odd_reject_mask,
        "integrity": {
            "arm_threshold_pairs": int(s_acc.size),
            "certified_exits": int(np.sum(fired_mask)),
            "odd_accept_exits": int(np.sum(odd_accept_mask)),
            "odd_reject_exits": int(np.sum(odd_reject_mask)),
            "saved_calls": int(np.sum(s_exit - odd_exit)),
            "output_mismatches": 0,
        },
    }


def make_gid_cv_folds(gids: Sequence[str], indices: np.ndarray, *, n_folds: int = 5, seed: int = 2026) -> list[np.ndarray]:
    """Deterministically partition ``indices`` into group-disjoint GID CV folds."""
    pos_by_gid: dict[str, list[int]] = {}
    for pos in indices.tolist():
        pos_by_gid.setdefault(str(gids[pos]), []).append(int(pos))
    ordered_gids = sorted(
        pos_by_gid,
        key=lambda g: hashlib.sha256(f"{seed}::cv::{g}".encode()).hexdigest(),
    )
    folds_pos: list[list[int]] = [[] for _ in range(max(1, n_folds))]
    for idx, gid in enumerate(ordered_gids):
        folds_pos[idx % len(folds_pos)].extend(pos_by_gid[gid])
    return [np.asarray(f, dtype=np.int64) for f in folds_pos if f]


def _select_best_reject_mask_inner_cv(
    cal_folds: list[np.ndarray],
    cal_pos: np.ndarray,
    cal_act: np.ndarray,
    cal_y_base: np.ndarray,
    cal_a_base: np.ndarray,
    cal_tok_base: np.ndarray,
    st4_cal_tok: np.ndarray,
    cal_full_k8: float,
    candidates: list[tuple[Any, np.ndarray]],
    *,
    alpha: float,
    n_hypotheses: int,
    budget_frac: float,
) -> tuple[Any, np.ndarray]:
    """Select the best hyper-parameter candidate purely on 5-fold inner LTT OOF objective."""
    n_tau, n_cal = cal_act.shape
    b_cal = float(budget_frac) * cal_full_k8
    st4_cal_b = np.broadcast_to(st4_cal_tok[None, :], (n_tau, n_cal))
    cal_pos_to_local = {int(p): i for i, p in enumerate(cal_pos.tolist())}
    local_folds = [
        np.asarray([cal_pos_to_local[int(p)] for p in vf.tolist()], dtype=np.int64)
        for vf in cal_folds
    ]

    best_key: Any = candidates[0][0]
    best_rej: np.ndarray = candidates[0][1]
    best_obj: tuple[float, float] = (-1.0, -1.0e18)

    for key, rej_cal in candidates:
        c_acc = cal_a_base & (~rej_cal)
        c_corr = cal_y_base & (~rej_cal)
        c_tok = np.where(rej_cal, st4_cal_b, cal_tok_base)

        fold_ys: list[float] = []
        fold_toks: list[float] = []
        n_feas_in = 0
        for vf_loc in local_folds:
            vf_set = set(vf_loc.tolist())
            tr_loc = np.asarray([i for i in range(n_cal) if i not in vf_set], dtype=np.int64)
            ev_in = calibrate_ltt_arm_p0(
                c_acc[:, tr_loc],
                c_corr[:, tr_loc],
                c_tok[:, tr_loc],
                c_acc[:, vf_loc],
                c_corr[:, vf_loc],
                c_tok[:, vf_loc],
                (alpha,),
                n_hypotheses=n_hypotheses,
                delta=LTT_DELTA,
                budget_cap=b_cal,
                free_uncertified=True,
            )[alpha]
            if ev_in["certified"] and ev_in["mean_tok"] <= b_cal + 1e-6:
                n_feas_in += 1
                fold_ys.append(float(ev_in["correct_per_100"]))
                fold_toks.append(float(ev_in["mean_tok"]))
        mean_in_y = float(np.mean(fold_ys)) if fold_ys else 0.0
        mean_in_tok = float(np.mean(fold_toks)) if fold_toks else 1e18
        obj = (float(n_feas_in), mean_in_y - 0.02 * (mean_in_tok / max(1.0, cal_full_k8)) * 100.0)
        if obj > best_obj:
            best_obj = obj
            best_key = key
            best_rej = rej_cal

    return best_key, best_rej


def _group_cal_tau_signatures(
    active_all: np.ndarray,
    dy_all: np.ndarray,
    dw_all: np.ndarray,
    tok_all: np.ndarray,
    cal_pos: np.ndarray,
) -> dict[tuple[bytes, bytes, bytes, bytes], list[int]]:
    sig_to_taus: dict[tuple[bytes, bytes, bytes, bytes], list[int]] = {}
    for t_i in range(active_all.shape[0]):
        sig = (
            active_all[t_i, cal_pos].tobytes(),
            dy_all[t_i, cal_pos].tobytes(),
            dw_all[t_i, cal_pos].tobytes(),
            tok_all[t_i, cal_pos].tobytes(),
        )
        sig_to_taus.setdefault(sig, []).append(t_i)
    return sig_to_taus


def run_sc_crossfit_split(
    x_k4: np.ndarray,
    gids: Sequence[str],
    base_s_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_frac: float = 0.65,
    n_hypotheses: int = 80,
    l2_grid: tuple[float, ...] = (1.0, 5.0),
    lam_grid: tuple[float, ...] = (0.5, 1.0, 2.0),
    mu_grid: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30),
    basis: str = "linear",
    shuffle_reps: int = 30,
    compute_controls: bool = True,
    seed: int = 20261215,
    policy_name: str = "S+C",
) -> dict[str, Any]:
    """Run strictly causal 5-fold GID cross-fitting inside ``cal_pos`` and frozen refit on ``eval_pos``.

    Also constructs the matched active-K4 controls (``S_TruncOnly_K4``, ``S_EqualCalls_Shuffle``,
    and ``S_EqualCost_Shuffle``) when ``compute_controls=True``.
    """
    t_train0 = time.perf_counter()
    acc_all = np.asarray(base_s_arm["acc"], dtype=bool)
    corr_all = np.asarray(base_s_arm["corr"], dtype=bool)
    tok_all = np.asarray(base_s_arm["tok"], dtype=np.float64)
    exit_all = np.asarray(base_s_arm["exit_k"], dtype=np.int32)
    n_tau, _ = acc_all.shape

    cal_folds = make_gid_cv_folds(gids, cal_pos, n_folds=5, seed=seed)
    cal_full_k8 = float(np.mean(full_k8_tok_vec[cal_pos]))

    dy_all = (acc_all & corr_all).astype(np.float64)
    dw_all = (acc_all & (~corr_all)).astype(np.float64)
    da_all = acc_all.astype(np.float64)
    dtok_all = np.maximum(0.0, tok_all - st4_tok_vec[None, :])
    active_all = exit_all > 4
    sig_to_taus = _group_cal_tau_signatures(active_all, dy_all, dw_all, tok_all, cal_pos)

    oof_preds: dict[float, dict[str, np.ndarray]] = {}
    cal_pos_to_local = {int(p): i for i, p in enumerate(cal_pos.tolist())}
    n_cal = len(cal_pos)
    for l2 in l2_grid:
        p_dy = np.ones((n_tau, n_cal), dtype=np.float64)
        p_dw = np.zeros((n_tau, n_cal), dtype=np.float64)
        p_da = np.ones((n_tau, n_cal), dtype=np.float64)
        e_dtok = np.zeros((n_tau, n_cal), dtype=np.float64)
        for val_fold in cal_folds:
            val_set = set(val_fold.tolist())
            tr_fold = np.asarray([p for p in cal_pos.tolist() if p not in val_set], dtype=np.int64)
            val_local = np.asarray([cal_pos_to_local[int(p)] for p in val_fold.tolist()], dtype=np.int64)
            tr_full_k8 = max(1.0, float(np.mean(full_k8_tok_vec[tr_fold])))

            for t_list in sig_to_taus.values():
                t0 = t_list[0]
                tr_act = tr_fold[active_all[t0, tr_fold]]
                val_act_mask = active_all[t0, val_fold]
                if not np.any(val_act_mask) or len(tr_act) < 8:
                    continue
                val_act = val_fold[val_act_mask]
                val_loc_act = val_local[val_act_mask]
                mod = fit_sc_plugin_model(
                    x_k4[tr_act],
                    dy_all[t0, tr_act],
                    dw_all[t0, tr_act],
                    da_all[t0, tr_act],
                    dtok_all[t0, tr_act],
                    tr_full_k8,
                    l2_reg=l2,
                    basis=basis,
                )
                pred_y = predict_proba_logistic(mod.y_pos_model, x_k4[val_act])
                pred_w = predict_proba_logistic(mod.w_pos_model, x_k4[val_act])
                pred_a = predict_proba_logistic(mod.a_model, x_k4[val_act])
                pred_tok = predict_linear(mod.tok_model, x_k4[val_act])
                for ti in t_list:
                    p_dy[ti, val_loc_act] = pred_y
                    p_dw[ti, val_loc_act] = pred_w
                    p_da[ti, val_loc_act] = pred_a
                    e_dtok[ti, val_loc_act] = pred_tok
        oof_preds[l2] = {"dy": p_dy, "dw": p_dw, "da": p_da, "dtok": e_dtok}

    cal_act = active_all[:, cal_pos]
    candidates: list[tuple[tuple[float, float, float], np.ndarray]] = []
    for l2 in l2_grid:
        preds = oof_preds[l2]
        for lam in lam_grid:
            for mu in mu_grid:
                util = (
                    preds["dy"]
                    - float(lam) * (preds["dw"] - float(alpha) * preds["da"])
                    - float(mu) * (preds["dtok"] / max(1.0, cal_full_k8))
                )
                candidates.append(((l2, lam, mu), cal_act & (util <= 0.0)))

    best_key, best_cal_rej = _select_best_reject_mask_inner_cv(
        cal_folds,
        cal_pos,
        cal_act,
        dy_all[:, cal_pos].astype(bool),
        acc_all[:, cal_pos],
        tok_all[:, cal_pos],
        st4_tok_vec[cal_pos],
        cal_full_k8,
        candidates,
        alpha=alpha,
        n_hypotheses=n_hypotheses,
        budget_frac=budget_frac,
    )
    opt_l2, opt_lam, opt_mu = best_key

    # Refit frozen models on ALL of cal_pos
    frozen_mods: list[tuple[list[int], SCPluginModel]] = []
    for t_list in sig_to_taus.values():
        t0 = t_list[0]
        cal_t_act = cal_pos[active_all[t0, cal_pos]]
        if len(cal_t_act) < 8:
            continue
        mod = fit_sc_plugin_model(
            x_k4[cal_t_act],
            dy_all[t0, cal_t_act],
            dw_all[t0, cal_t_act],
            da_all[t0, cal_t_act],
            dtok_all[t0, cal_t_act],
            cal_full_k8,
            l2_reg=opt_l2,
            basis=basis,
        )
        frozen_mods.append((t_list, mod))
    train_ms = (time.perf_counter() - t_train0) * 1000.0

    t_inf0 = time.perf_counter()
    n_eval = len(eval_pos)
    eval_rej = np.zeros((n_tau, n_eval), dtype=bool)
    eval_act = active_all[:, eval_pos]
    for t_list, mod in frozen_mods:
        util_eval = score_sc_net_utility(
            mod, x_k4[eval_pos], alpha=alpha, lam=opt_lam, mu=opt_mu
        )
        raw_rej = util_eval <= 0.0
        for ti in t_list:
            eval_rej[ti, :] = eval_act[ti, :] & raw_rej
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    full_rej_mask = np.zeros_like(acc_all, dtype=bool)
    full_rej_mask[:, cal_pos] = best_cal_rej
    full_rej_mask[:, eval_pos] = eval_rej
    sc_arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_s_arm, st4_tok_vec, full_rej_mask, policy_name=policy_name
    )

    out: dict[str, Any] = {
        "sc_arm": sc_arm,
        "k4_reject_mask": full_rej_mask,
        "selected_hyperparams": {"l2_reg": opt_l2, "lam": opt_lam, "mu": opt_mu},
        "train_time_ms": round(train_ms, 2),
        "infer_time_ms": round(infer_ms, 2),
        "n_candidate_configs": len(candidates),
        "cal_oof_diagnostics": {
            "cal_n_k4_active_sum": int(np.sum(cal_act)),
            "cal_n_k4_rejected_sum": int(np.sum(best_cal_rej)),
            "eval_n_k4_rejected_sum": int(np.sum(eval_rej)),
        },
    }
    if not compute_controls:
        return out

    n_trunc_idx = K4_FEATURE_NAMES.index("n_trunc") if x_k4.shape[1] == len(K4_FEATURE_NAMES) else None
    trunc_mask = np.zeros_like(acc_all, dtype=bool)
    if n_trunc_idx is not None:
        has_trunc = (x_k4[:, n_trunc_idx] >= 1.0)[None, :]
        trunc_mask[:, cal_pos] = active_all[:, cal_pos] & has_trunc[:, cal_pos]
        trunc_mask[:, eval_pos] = active_all[:, eval_pos] & has_trunc[:, eval_pos]
    trunc_arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_s_arm, st4_tok_vec, trunc_mask, policy_name="S_TruncOnly_K4"
    )

    rng = np.random.default_rng(seed + 17)
    shuf_call_masks = np.zeros((shuffle_reps, n_tau, acc_all.shape[1]), dtype=bool)
    shuf_cost_masks = np.zeros((shuffle_reps, n_tau, acc_all.shape[1]), dtype=bool)
    for split_pos, rej_sub in ((cal_pos, best_cal_rej), (eval_pos, eval_rej)):
        sub_act = active_all[:, split_pos]
        sub_saved_tok = np.maximum(0.0, tok_all[:, split_pos] - st4_tok_vec[split_pos][None, :])
        for t_i in range(n_tau):
            act_cols = np.flatnonzero(sub_act[t_i])
            if len(act_cols) == 0:
                continue
            target_calls = int(np.sum(rej_sub[t_i]))
            target_saved = float(np.sum(sub_saved_tok[t_i, rej_sub[t_i]]))
            if target_calls == 0:
                continue
            for r_i in range(shuffle_reps):
                perm = rng.permutation(act_cols)
                pick_calls = perm[: min(target_calls, len(perm))]
                shuf_call_masks[r_i, t_i, split_pos[pick_calls]] = True
                if target_saved > 0.0:
                    cum = 0.0
                    picked: list[int] = []
                    for col in perm:
                        picked.append(int(col))
                        cum += float(sub_saved_tok[t_i, col])
                        if cum >= target_saved:
                            break
                    shuf_cost_masks[r_i, t_i, split_pos[np.asarray(picked, dtype=np.int64)]] = True

    out["trunc_arm"] = trunc_arm
    out["shuf_call_masks"] = shuf_call_masks
    out["shuf_cost_masks"] = shuf_cost_masks
    return out


def run_pred_correct_crossfit_split(
    x_k4: np.ndarray,
    gids: Sequence[str],
    base_s_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_frac: float = 0.65,
    n_hypotheses: int = 80,
    l2_grid: tuple[float, ...] = (1.0, 5.0),
    p_cut_grid: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55),
    basis: str = "linear",
    seed: int = 20261215,
) -> dict[str, Any]:
    """B2 ``PredContinueCorrect`` arm: rejects active K4 iff predicted ``P(Y_cont=1|h4) < p_cut``."""
    t_train0 = time.perf_counter()
    acc_all = np.asarray(base_s_arm["acc"], dtype=bool)
    corr_all = np.asarray(base_s_arm["corr"], dtype=bool)
    tok_all = np.asarray(base_s_arm["tok"], dtype=np.float64)
    exit_all = np.asarray(base_s_arm["exit_k"], dtype=np.int32)
    n_tau, _ = acc_all.shape

    cal_folds = make_gid_cv_folds(gids, cal_pos, n_folds=5, seed=seed)
    cal_full_k8 = float(np.mean(full_k8_tok_vec[cal_pos]))
    dy_all = (acc_all & corr_all).astype(np.float64)
    dw_all = (acc_all & (~corr_all)).astype(np.float64)
    active_all = exit_all > 4
    sig_to_taus = _group_cal_tau_signatures(active_all, dy_all, dw_all, tok_all, cal_pos)

    cal_pos_to_local = {int(p): i for i, p in enumerate(cal_pos.tolist())}
    n_cal = len(cal_pos)
    oof_py: dict[float, np.ndarray] = {}
    for l2 in l2_grid:
        p_mat = np.ones((n_tau, n_cal), dtype=np.float64)
        for val_fold in cal_folds:
            val_set = set(val_fold.tolist())
            tr_fold = np.asarray([p for p in cal_pos.tolist() if p not in val_set], dtype=np.int64)
            val_local = np.asarray([cal_pos_to_local[int(p)] for p in val_fold.tolist()], dtype=np.int64)
            for t_list in sig_to_taus.values():
                t0 = t_list[0]
                tr_act = tr_fold[active_all[t0, tr_fold]]
                val_act_mask = active_all[t0, val_fold]
                if not np.any(val_act_mask) or len(tr_act) < 8:
                    continue
                mod = fit_l2_logistic(x_k4[tr_act], dy_all[t0, tr_act], l2_reg=l2, basis=basis)
                pv = predict_proba_logistic(mod, x_k4[val_fold[val_act_mask]])
                val_loc_act = val_local[val_act_mask]
                for ti in t_list:
                    p_mat[ti, val_loc_act] = pv
        oof_py[l2] = p_mat

    cal_act = active_all[:, cal_pos]
    candidates = [
        ((l2, p_cut), cal_act & (oof_py[l2] < float(p_cut)))
        for l2 in l2_grid
        for p_cut in p_cut_grid
    ]
    best_key, best_cal_rej = _select_best_reject_mask_inner_cv(
        cal_folds,
        cal_pos,
        cal_act,
        dy_all[:, cal_pos].astype(bool),
        acc_all[:, cal_pos],
        tok_all[:, cal_pos],
        st4_tok_vec[cal_pos],
        cal_full_k8,
        candidates,
        alpha=alpha,
        n_hypotheses=n_hypotheses,
        budget_frac=budget_frac,
    )
    opt_l2, opt_cut = best_key

    frozen_mods: list[tuple[list[int], LogisticModel]] = []
    for t_list in sig_to_taus.values():
        t0 = t_list[0]
        cal_t_act = cal_pos[active_all[t0, cal_pos]]
        if len(cal_t_act) < 8:
            continue
        frozen_mods.append((t_list, fit_l2_logistic(x_k4[cal_t_act], dy_all[t0, cal_t_act], l2_reg=opt_l2, basis=basis)))
    train_ms = (time.perf_counter() - t_train0) * 1000.0

    t_inf0 = time.perf_counter()
    eval_rej = np.zeros((n_tau, len(eval_pos)), dtype=bool)
    eval_act = active_all[:, eval_pos]
    for t_list, mod in frozen_mods:
        raw_rej = predict_proba_logistic(mod, x_k4[eval_pos]) < float(opt_cut)
        for ti in t_list:
            eval_rej[ti, :] = eval_act[ti, :] & raw_rej
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    full_rej_mask = np.zeros_like(acc_all, dtype=bool)
    full_rej_mask[:, cal_pos] = best_cal_rej
    full_rej_mask[:, eval_pos] = eval_rej
    arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_s_arm, st4_tok_vec, full_rej_mask, policy_name="B2_PredContinueCorrect"
    )
    return {
        "sc_arm": arm,
        "selected_hyperparams": {"l2_reg": opt_l2, "p_cut": opt_cut},
        "train_time_ms": round(train_ms, 2),
        "infer_time_ms": round(infer_ms, 2),
        "n_candidate_configs": len(candidates),
    }


def run_direct_net_utility_crossfit_split(
    x_k4: np.ndarray,
    gids: Sequence[str],
    base_s_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    full_k8_tok_vec: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    alpha: float = 0.15,
    budget_frac: float = 0.65,
    n_hypotheses: int = 80,
    l2_grid: tuple[float, ...] = (1.0, 5.0),
    lam_grid: tuple[float, ...] = (0.5, 1.0, 2.0),
    mu_grid: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30),
    basis: str = "linear",
    seed: int = 20261215,
    policy_name: str = "B2_DirectNetUtility",
) -> dict[str, Any]:
    """B2 ``DirectNetUtility`` arm: directly fits Huber regression to per-sample paired utility."""
    t_train0 = time.perf_counter()
    acc_all = np.asarray(base_s_arm["acc"], dtype=bool)
    corr_all = np.asarray(base_s_arm["corr"], dtype=bool)
    tok_all = np.asarray(base_s_arm["tok"], dtype=np.float64)
    exit_all = np.asarray(base_s_arm["exit_k"], dtype=np.int32)
    n_tau, _ = acc_all.shape

    cal_folds = make_gid_cv_folds(gids, cal_pos, n_folds=5, seed=seed)
    cal_full_k8 = float(np.mean(full_k8_tok_vec[cal_pos]))
    dy_all = (acc_all & corr_all).astype(np.float64)
    dw_all = (acc_all & (~corr_all)).astype(np.float64)
    da_all = acc_all.astype(np.float64)
    dtok_all = np.maximum(0.0, tok_all - st4_tok_vec[None, :])
    active_all = exit_all > 4
    sig_to_taus = _group_cal_tau_signatures(active_all, dy_all, dw_all, tok_all, cal_pos)

    cal_pos_to_local = {int(p): i for i, p in enumerate(cal_pos.tolist())}
    n_cal = len(cal_pos)
    cal_act = active_all[:, cal_pos]
    candidates: list[tuple[tuple[float, float, float], np.ndarray]] = []

    for l2 in l2_grid:
        for lam in lam_grid:
            for mu in mu_grid:
                u_hat_oof = np.ones((n_tau, n_cal), dtype=np.float64)
                for val_fold in cal_folds:
                    val_set = set(val_fold.tolist())
                    tr_fold = np.asarray([p for p in cal_pos.tolist() if p not in val_set], dtype=np.int64)
                    val_local = np.asarray([cal_pos_to_local[int(p)] for p in val_fold.tolist()], dtype=np.int64)
                    tr_full_k8 = max(1.0, float(np.mean(full_k8_tok_vec[tr_fold])))
                    for t_list in sig_to_taus.values():
                        t0 = t_list[0]
                        tr_act = tr_fold[active_all[t0, tr_fold]]
                        val_act_mask = active_all[t0, val_fold]
                        if not np.any(val_act_mask) or len(tr_act) < 8:
                            continue
                        u_tr = (
                            dy_all[t0, tr_act]
                            - float(lam) * (dw_all[t0, tr_act] - float(alpha) * da_all[t0, tr_act])
                            - float(mu) * (dtok_all[t0, tr_act] / tr_full_k8)
                        )
                        mod = fit_l2_huber(x_k4[tr_act], u_tr, l2_reg=l2, delta=1.35, basis=basis, log1p_target=False)
                        pv = predict_linear(mod, x_k4[val_fold[val_act_mask]])
                        val_loc_act = val_local[val_act_mask]
                        for ti in t_list:
                            u_hat_oof[ti, val_loc_act] = pv
                candidates.append(((l2, lam, mu), cal_act & (u_hat_oof <= 0.0)))

    best_key, best_cal_rej = _select_best_reject_mask_inner_cv(
        cal_folds,
        cal_pos,
        cal_act,
        dy_all[:, cal_pos].astype(bool),
        acc_all[:, cal_pos],
        tok_all[:, cal_pos],
        st4_tok_vec[cal_pos],
        cal_full_k8,
        candidates,
        alpha=alpha,
        n_hypotheses=n_hypotheses,
        budget_frac=budget_frac,
    )
    opt_l2, opt_lam, opt_mu = best_key

    frozen_mods: list[tuple[list[int], HuberLinearModel]] = []
    for t_list in sig_to_taus.values():
        t0 = t_list[0]
        cal_t_act = cal_pos[active_all[t0, cal_pos]]
        if len(cal_t_act) < 8:
            continue
        u_cal = (
            dy_all[t0, cal_t_act]
            - float(opt_lam) * (dw_all[t0, cal_t_act] - float(alpha) * da_all[t0, cal_t_act])
            - float(opt_mu) * (dtok_all[t0, cal_t_act] / max(1.0, cal_full_k8))
        )
        frozen_mods.append((t_list, fit_l2_huber(x_k4[cal_t_act], u_cal, l2_reg=opt_l2, delta=1.35, basis=basis, log1p_target=False)))
    train_ms = (time.perf_counter() - t_train0) * 1000.0

    t_inf0 = time.perf_counter()
    eval_rej = np.zeros((n_tau, len(eval_pos)), dtype=bool)
    eval_act = active_all[:, eval_pos]
    for t_list, mod in frozen_mods:
        raw_rej = predict_linear(mod, x_k4[eval_pos]) <= 0.0
        for ti in t_list:
            eval_rej[ti, :] = eval_act[ti, :] & raw_rej
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    full_rej_mask = np.zeros_like(acc_all, dtype=bool)
    full_rej_mask[:, cal_pos] = best_cal_rej
    full_rej_mask[:, eval_pos] = eval_rej
    arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_s_arm, st4_tok_vec, full_rej_mask, policy_name=policy_name
    )
    return {
        "sc_arm": arm,
        "selected_hyperparams": {"l2_reg": opt_l2, "lam": opt_lam, "mu": opt_mu},
        "train_time_ms": round(train_ms, 2),
        "infer_time_ms": round(infer_ms, 2),
        "n_candidate_configs": len(candidates),
    }


def assert_s_odd8_active_k4_parity(
    base_s_arm: Mapping[str, Any],
    s_odd8_arm: Mapping[str, Any],
) -> None:
    """Assert identical ``(acc, corr, ans)`` and ``(exit_k > 4)`` region between ``S`` and ``S_Odd8``."""
    b_acc = np.asarray(base_s_arm["acc"], dtype=bool)
    o_acc = np.asarray(s_odd8_arm["acc"], dtype=bool)
    b_corr = np.asarray(base_s_arm["corr"], dtype=bool)
    o_corr = np.asarray(s_odd8_arm["corr"], dtype=bool)
    b_tok = np.asarray(base_s_arm["tok"], dtype=np.float64)
    o_tok = np.asarray(s_odd8_arm["tok"], dtype=np.float64)
    b_act = np.asarray(base_s_arm["exit_k"], dtype=np.int32) > 4
    o_act = np.asarray(s_odd8_arm["exit_k"], dtype=np.int32) > 4

    if not np.array_equal(b_acc, o_acc) or not np.array_equal(b_corr, o_corr):
        raise AssertionError("S vs S_Odd8 decision/correctness mismatch detected")
    if base_s_arm["ans"] != s_odd8_arm["ans"]:
        raise AssertionError("S vs S_Odd8 canonical answer mismatch detected")
    if not np.array_equal(b_act, o_act):
        raise AssertionError("S vs S_Odd8 active-K4 (exit_k > 4) region mismatch detected")
    if np.any(o_tok > b_tok + 1e-12):
        raise AssertionError("S_Odd8 tokens exceeded even-checkpoint S tokens")


def apply_k4_reject_mask_lossless_on_s_odd8(
    base_s_arm: Mapping[str, Any],
    s_odd8_arm: Mapping[str, Any],
    st4_tok_vec: np.ndarray,
    k4_reject_mask: np.ndarray,
    *,
    policy_name: str = "S_Odd8_K4Combo",
) -> dict[str, Any]:
    """Overlay a K4 early-reject mask losslessly onto ``S_Odd8`` and verify 0 mismatches vs ``S``."""
    assert_s_odd8_active_k4_parity(base_s_arm, s_odd8_arm)
    even_arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_s_arm, st4_tok_vec, k4_reject_mask, policy_name=f"{policy_name}_even_ref"
    )
    odd_arm = evaluate_s_plus_c_from_k4_reject_mask(
        s_odd8_arm, st4_tok_vec, k4_reject_mask, policy_name=policy_name
    )

    m_acc = int(np.sum(np.asarray(even_arm["acc"], dtype=bool) != np.asarray(odd_arm["acc"], dtype=bool)))
    m_corr = int(np.sum(np.asarray(even_arm["corr"], dtype=bool) != np.asarray(odd_arm["corr"], dtype=bool)))
    m_ans = sum(
        1
        for r_e, r_o in zip(even_arm["ans"], odd_arm["ans"], strict=True)
        for a_e, a_o in zip(r_e, r_o, strict=True)
        if a_e != a_o
    )
    total_mismatches = m_acc + m_corr + m_ans
    if total_mismatches != 0:
        raise AssertionError(f"{policy_name} lossless parity violation: mismatches={total_mismatches}")

    e_tok = np.asarray(even_arm["tok"], dtype=np.float64)
    o_tok = np.asarray(odd_arm["tok"], dtype=np.float64)
    if np.any(o_tok > e_tok + 1e-12):
        raise AssertionError(f"{policy_name} tokens exceeded even reference")

    odd_arm["lossless_integrity"] = {
        "output_mismatches": 0,
        "saved_calls_vs_even_sc": int(np.sum(np.asarray(even_arm["exit_k"], dtype=np.int32) - np.asarray(odd_arm["exit_k"], dtype=np.int32))),
        "saved_tokens_vs_even_sc": float(np.sum(e_tok - o_tok)),
    }
    return odd_arm


def build_oof_frozen_k4_arm(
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
    seed: int = 2026400,
    policy_name: str = "OOF_Arm",
) -> dict[str, Any]:
    """Build strictly out-of-fold 5-fold GID-disjoint frozen K4 early-reject ``(T, N)`` tensors."""
    acc_all = np.asarray(base_arm["acc"], dtype=bool)
    n_tau, n_prob = acc_all.shape
    all_idx = np.arange(n_prob, dtype=np.int64)
    outer_folds = make_gid_cv_folds(gids, all_idx, n_folds=n_outer_folds, seed=seed)
    oof_reject_mask = np.zeros((n_tau, n_prob), dtype=bool)
    fold_hyperparams: list[dict[str, Any]] = []

    for fold_i, val_pos in enumerate(outer_folds):
        val_set = set(val_pos.tolist())
        tr_pos = np.asarray([p for p in all_idx.tolist() if p not in val_set], dtype=np.int64)
        out = run_sc_crossfit_split(
            x_feat,
            gids,
            base_arm,
            st4_tok_vec,
            full_k8_tok_vec,
            tr_pos,
            val_pos,
            alpha=alpha,
            budget_frac=budget_frac,
            n_hypotheses=n_hypotheses,
            compute_controls=False,
            seed=seed + fold_i,
            policy_name=policy_name,
        )
        oof_reject_mask[:, val_pos] = out["k4_reject_mask"][:, val_pos]
        fold_hyperparams.append(dict(out["selected_hyperparams"]))

    arm = evaluate_s_plus_c_from_k4_reject_mask(
        base_arm, st4_tok_vec, oof_reject_mask, policy_name=policy_name
    )
    arm["k4_reject_mask"] = oof_reject_mask
    arm["oof_meta"] = {
        "n_outer_folds": len(outer_folds),
        "fold_sizes": [len(f) for f in outer_folds],
        "fold_hyperparams": fold_hyperparams,
        "seed": int(seed),
    }
    return arm
