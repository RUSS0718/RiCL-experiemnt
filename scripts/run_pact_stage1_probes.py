"""Stage 1 lightweight mechanism probes (0 API / 0 GPU): Probe 1A + Probe 1B + Certified-VoI-PACT.

Tests targeted fixes for the two Stage 0 red-team findings without any PRM retraining or API calls:
  - Probe 1B (Prefix-Causal K4->K8 VoI Brake): PACT_NoUnanK8, PACT_DisagreeGate, PACT_VoI_Learned
    (strictly Hard-201 OOF / non-BeyondAIME / full-Hard-201 fitted Ridge predictor), with mandatory
    5-seed matched-budget random stop control across all 7 datasets.
  - Probe 1A (Cross-Tier Calibration & LTT-Coupled Escalate-before-Abstain):
    Bayesian sample-size shrinkage TPCS (m=0.5, 1.0), Hard-201 OOF Per-K Platt alignment, and
    single-scalar LTT-coupled sequential policies `Certified_PACT_*` (plus joint `Certified_PACT_VoI`),
    evaluated head-to-head against RISC (EMNLP 2026) under group-isolated 50/50 LTT,
    Hard-201->Target zero-tuning LTT transfer, and matched empirical risk coverage.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from scripts.run_pact_stage0_redteam import (
    ALL_7_DATASETS,
    LOCK_PATH,
    RISK_ALPHAS_EMP,
    RISK_ALPHAS_LTT,
    RISK_ALPHAS_TRANSFER,
    _calibrate_ltt_fast,
    _clopper_pearson_upper_cached,
    _eval_risc_fixed_k,
    _fmt_ci,
    _fmt_num,
    _group_bootstrap_weights_from_gids,
    _load_all_redteam_datasets,
    _make_shared_bootstrap_context,
    _max_cov_at_emp_risk_batch_multi,
    _max_cov_at_emp_risk_single,
    _paired_diff_from_curves,
    _pooled_5seed_stoploss_bootstrap,
    _precompute_bootstrap_curves,
    _split_group_ids_50_50,
)
from scripts.run_pact_upgrade_suite import (
    STAGE2_DIR,
    _score_fn_from_map,
    _summarize_selective_draws,
)
from sharppar.evaluation.trustworthy import TrustworthyItem
from sharppar.parallel import (
    compute_tpcs_support,
    ensure_canonical_answers,
    fit_platt_calibrator,
    serialize_calibrator,
)
from sharppar.parallel.evaluation import _summarize_bootstrap_diff

OUT_DIR = REPO_ROOT / "results" / "pact_stage1_probes"
VOI_FEAT_NAMES: tuple[str, ...] = (
    "is_unanimous_4",
    "top_cnt_frac",
    "vote_margin_frac",
    "max_v4",
    "n_valid_frac",
    "cross_fam_agree",
)


# ---------------------------------------------------------------------------
# Prefix Cache Extraction (Single Shared Pass per Dataset)
# ---------------------------------------------------------------------------


def _extract_k4_state(
    a_k4: list[dict[str, Any]],
    b_k4: list[dict[str, Any]],
    sfn: Any,
) -> dict[str, Any]:
    """Extract strictly causal K=2 and K=4 prefix sufficient statistics & 6 VoI features."""
    # Tier 1 (K=2)
    pair = [a_k4[0], b_k4[0]]
    c2 = ensure_canonical_answers(pair)
    ok0 = (not pair[0].get("is_length_truncated")) and (c2[0] is not None) and (not pair[0].get("skip_prm"))
    ok1 = (not pair[1].get("is_length_truncated")) and (c2[1] is not None) and (not pair[1].get("skip_prm"))
    v0 = 0.0 if pair[0].get("skip_prm") else float(sfn(pair[0]))
    v1 = 0.0 if pair[1].get("skip_prm") else float(sfn(pair[1]))
    agree_t1 = bool(ok0 and ok1 and c2[0] == c2[1])
    gate_t1 = bool(agree_t1 and min(v0, v1) >= 0.50)

    ws2 = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in pair]
    r2, tpcs2 = compute_tpcs_support(pair, ws2, variant="full_tpcs")
    tok2 = sum(int(t["total_tokens"]) for t in pair)

    # Tier 2 (K=4)
    k4 = a_k4[:2] + b_k4[:2]
    c4 = ensure_canonical_answers(k4)
    valid_flags = [(not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm")) for t, c in zip(k4, c4)]
    valid_canons = [str(c) for ok, c in zip(valid_flags, c4) if ok]
    valid_vs = [float(sfn(t)) for ok, t in zip(valid_flags, k4) if ok]
    n_valid = len(valid_canons)

    counts = collections.Counter(valid_canons)
    if counts:
        ordered_cnts = counts.most_common()
        top_ans, top_cnt = ordered_cnts[0]
        second_cnt = ordered_cnts[1][1] if len(ordered_cnts) > 1 else 0
    else:
        top_ans, top_cnt, second_cnt = None, 0, 0

    if top_ans is not None and top_cnt >= 3:
        win_vs = [float(sfn(t)) for ok, t, c in zip(valid_flags, k4, c4) if ok and str(c) == top_ans]
        gate_t2 = (sum(win_vs) / max(1, len(win_vs))) >= 0.50
    else:
        gate_t2 = False

    ws4 = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in k4]
    r4, tpcs4 = compute_tpcs_support(k4, ws4, variant="full_tpcs")
    tok4 = sum(int(t["total_tokens"]) for t in k4)

    # Cross-family K4 agreement (A[:2] winner vs B[:2] winner)
    wa = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in a_k4[:2]]
    wb = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in b_k4[:2]]
    ra_sub, _ = compute_tpcs_support(a_k4[:2], wa, variant="full_tpcs")
    rb_sub, _ = compute_tpcs_support(b_k4[:2], wb, variant="full_tpcs")
    ma, mb = ra_sub["majority_answer"], rb_sub["majority_answer"]
    if ma is not None and mb is not None:
        cm = ensure_canonical_answers(
            [
                {"extracted_answer": ma, "is_length_truncated": False},
                {"extracted_answer": mb, "is_length_truncated": False},
            ]
        )
        cross_fam_agree = 1.0 if (cm[0] is not None and cm[0] == cm[1]) else 0.0
    else:
        cross_fam_agree = 0.0

    is_unan_4 = 1.0 if (n_valid == 4 and top_cnt == 4) else 0.0
    max_v4 = max(valid_vs) if valid_vs else 0.0
    feats = [
        is_unan_4,
        top_cnt / 4.0,
        (top_cnt - second_cnt) / 4.0,
        max_v4,
        n_valid / 4.0,
        cross_fam_agree,
    ]

    # Tier 3 (K=8)
    k8 = a_k4 + b_k4
    ws8 = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in k8]
    r8, tpcs8 = compute_tpcs_support(k8, ws8, variant="full_tpcs")
    tok8 = sum(int(t["total_tokens"]) for t in k8)

    # RISC fixed-K4 and fixed-K8 additive & TPCS signals
    ra4_has, ra4_corr, ra4_conf, _ = _eval_risc_fixed_k(k4, sfn, variant="risc_add")
    ra8_has, ra8_corr, ra8_conf, _ = _eval_risc_fixed_k(k8, sfn, variant="risc_add")

    return {
        "agree_t1": agree_t1,
        "gate_t1": gate_t1,
        "gate_t2": gate_t2,
        "n_valid_4": n_valid,
        "top_cnt_4": top_cnt,
        "max_v4": max_v4,
        "is_unan_4": is_unan_4 > 0.5,
        "disagree_gate_pass": (n_valid < 4) or (top_cnt < 4 and max_v4 >= 0.50),
        "feats": feats,
        "has2": r2["majority_answer"] is not None,
        "corr2": bool(r2["majority_answer"] is not None and r2["majority_correct"]),
        "tpcs2": float(tpcs2),
        "tok2": tok2,
        "has4": r4["majority_answer"] is not None,
        "corr4": bool(r4["majority_answer"] is not None and r4["majority_correct"]),
        "tpcs4": float(tpcs4),
        "tok4": tok4,
        "has8": r8["majority_answer"] is not None,
        "corr8": bool(r8["majority_answer"] is not None and r8["majority_correct"]),
        "tpcs8": float(tpcs8),
        "tok8": tok8,
        "risc_add_k4": (ra4_has, ra4_corr, ra4_conf, tok4),
        "risc_add_k8": (ra8_has, ra8_corr, ra8_conf, tok8),
    }


def _build_prefix_cache(
    ds: dict[str, Any],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """Build vectorized (n_perms, n_prob) prefix state arrays for a single dataset."""
    pids = ds["pids"]
    n_prob = len(pids)
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
    gids = [str(fam_a[p][0]["question_group_id"]) for p in pids]

    shape = (n_perms, n_prob)
    arr: dict[str, Any] = {
        "pids": pids,
        "gids": gids,
        "agree_t1": np.zeros(shape, dtype=bool),
        "gate_t1": np.zeros(shape, dtype=bool),
        "gate_t2": np.zeros(shape, dtype=bool),
        "is_unan_4": np.zeros(shape, dtype=bool),
        "disagree_gate_pass": np.zeros(shape, dtype=bool),
        "feats": np.zeros((n_perms, n_prob, len(VOI_FEAT_NAMES)), dtype=np.float64),
        "has2": np.zeros(shape, dtype=bool),
        "corr2": np.zeros(shape, dtype=bool),
        "tpcs2": np.zeros(shape, dtype=np.float64),
        "tok2": np.zeros(shape, dtype=np.float64),
        "has4": np.zeros(shape, dtype=bool),
        "corr4": np.zeros(shape, dtype=bool),
        "tpcs4": np.zeros(shape, dtype=np.float64),
        "tok4": np.zeros(shape, dtype=np.float64),
        "has8": np.zeros(shape, dtype=bool),
        "corr8": np.zeros(shape, dtype=bool),
        "tpcs8": np.zeros(shape, dtype=np.float64),
        "tok8": np.zeros(shape, dtype=np.float64),
        "ra4_has": np.zeros(shape, dtype=bool),
        "ra4_corr": np.zeros(shape, dtype=bool),
        "ra4_conf": np.zeros(shape, dtype=np.float64),
        "ra8_has": np.zeros(shape, dtype=bool),
        "ra8_corr": np.zeros(shape, dtype=bool),
        "ra8_conf": np.zeros(shape, dtype=np.float64),
    }

    rng = random.Random(seed)
    for d_i in range(n_perms):
        for p_i, pid in enumerate(pids):
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            st = _extract_k4_state(a_tr[:4], b_tr[:4], sfn)
            for k in (
                "agree_t1",
                "gate_t1",
                "gate_t2",
                "is_unan_4",
                "disagree_gate_pass",
                "has2",
                "corr2",
                "tpcs2",
                "tok2",
                "has4",
                "corr4",
                "tpcs4",
                "tok4",
                "has8",
                "corr8",
                "tpcs8",
                "tok8",
            ):
                arr[k][d_i, p_i] = st[k]
            arr["feats"][d_i, p_i] = st["feats"]
            arr["ra4_has"][d_i, p_i], arr["ra4_corr"][d_i, p_i], arr["ra4_conf"][d_i, p_i], _ = st["risc_add_k4"]
            arr["ra8_has"][d_i, p_i], arr["ra8_corr"][d_i, p_i], arr["ra8_conf"][d_i, p_i], _ = st["risc_add_k8"]

    return arr


# ---------------------------------------------------------------------------
# Strict Hard-201 OOF / Non-BeyondAIME / Full Fitting for VoI & Per-K Platt
# ---------------------------------------------------------------------------


def _fit_ridge_voi_from_mask(cache: dict[str, Any], pid_mask: np.ndarray, *, l2_alpha: float = 10.0) -> dict[str, Any]:
    """Fit L2 Ridge predictor for E[corr8 - corr4 | s4] strictly on escalated Tier-2 rows."""
    esc_mask = (~cache["gate_t1"]) & (~cache["gate_t2"]) & pid_mask[None, :]
    X = cache["feats"][esc_mask]
    y = cache["corr8"][esc_mask].astype(np.float64) - cache["corr4"][esc_mask].astype(np.float64)
    if len(X) < 10:
        return {"mu": [0.0] * len(VOI_FEAT_NAMES), "sd": [1.0] * len(VOI_FEAT_NAMES), "w": [0.0] * len(VOI_FEAT_NAMES), "b": 0.0, "n_rows": len(X)}
    mu = np.mean(X, axis=0)
    sd = np.where(np.std(X, axis=0) > 1e-8, np.std(X, axis=0), 1.0)
    Xs = (X - mu) / sd
    y_mean = float(np.mean(y))
    yc = y - y_mean
    d = Xs.shape[1]
    w = np.linalg.solve(Xs.T @ Xs + l2_alpha * np.eye(d), Xs.T @ yc)
    return {
        "mu": [float(v) for v in mu],
        "sd": [float(v) for v in sd],
        "w": [float(v) for v in w],
        "b": y_mean,
        "n_rows": int(len(X)),
        "mean_target": round(y_mean, 5),
    }


def _predict_ridge_voi(feats: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    mu = np.asarray(model["mu"], dtype=np.float64)
    sd = np.asarray(model["sd"], dtype=np.float64)
    w = np.asarray(model["w"], dtype=np.float64)
    return ((feats - mu) / sd) @ w + float(model["b"])


def _fit_perk_platt_from_mask(cache: dict[str, Any], pid_mask: np.ndarray) -> tuple[Any, Any, Any]:
    """Fit separate Platt calibrators for K=2, K=4, K=8 TPCS scores strictly on masked Hard-201 problems."""
    m = np.broadcast_to(pid_mask[None, :], cache["corr2"].shape)
    c2 = fit_platt_calibrator(cache["tpcs2"][m], cache["corr2"][m].astype(np.int32))
    c4 = fit_platt_calibrator(cache["tpcs4"][m], cache["corr4"][m].astype(np.int32))
    c8 = fit_platt_calibrator(cache["tpcs8"][m], cache["corr8"][m].astype(np.int32))
    return c2, c4, c8


def _fit_hard201_models(h201_cache: dict[str, Any], ba_pids: set[str]) -> dict[str, Any]:
    """Fit OOF (5-fold), non-BeyondAIME (101p), and full Hard-201 (201p) VoI + Per-K Platt models."""
    folds = json.loads((STAGE2_DIR / "folds_5.json").read_text(encoding="utf-8"))
    pids = h201_cache["pids"]
    gids = h201_cache["gids"]
    fold_arr = np.asarray([folds.get(g, 0) for g in gids], dtype=np.int32)
    ba_mask = np.asarray([p in ba_pids for p in pids], dtype=bool)
    all_mask = np.ones(len(pids), dtype=bool)

    voi_oof = {f: _fit_ridge_voi_from_mask(h201_cache, fold_arr != f) for f in range(5)}
    voi_noba = _fit_ridge_voi_from_mask(h201_cache, ~ba_mask)
    voi_full = _fit_ridge_voi_from_mask(h201_cache, all_mask)

    platt_oof = {f: _fit_perk_platt_from_mask(h201_cache, fold_arr != f) for f in range(5)}
    platt_noba = _fit_perk_platt_from_mask(h201_cache, ~ba_mask)
    platt_full = _fit_perk_platt_from_mask(h201_cache, all_mask)

    return {
        "fold_arr": fold_arr,
        "voi_oof": voi_oof,
        "voi_noba": voi_noba,
        "voi_full": voi_full,
        "platt_oof": platt_oof,
        "platt_noba": platt_noba,
        "platt_full": platt_full,
    }


def _apply_hard201_models_to_cache(
    ds_name: str,
    cache: dict[str, Any],
    h201_models: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free VoI predictions & Per-K Platt calibrated scores for any dataset."""
    n_perms, n_prob = cache["corr2"].shape
    voi_pred = np.zeros((n_perms, n_prob), dtype=np.float64)
    p2 = np.zeros((n_perms, n_prob), dtype=np.float64)
    p4 = np.zeros((n_perms, n_prob), dtype=np.float64)
    p8 = np.zeros((n_perms, n_prob), dtype=np.float64)

    if ds_name == "Hard-201":
        fold_arr = h201_models["fold_arr"]
        for f in range(5):
            fm = fold_arr == f
            voi_pred[:, fm] = _predict_ridge_voi(cache["feats"][:, fm, :], h201_models["voi_oof"][f])
            c2, c4, c8 = h201_models["platt_oof"][f]
            p2[:, fm] = c2.predict(cache["tpcs2"][:, fm])
            p4[:, fm] = c4.predict(cache["tpcs4"][:, fm])
            p8[:, fm] = c8.predict(cache["tpcs8"][:, fm])
    else:
        vm = h201_models["voi_noba"] if ds_name == "BeyondAIME-100" else h201_models["voi_full"]
        c2, c4, c8 = h201_models["platt_noba"] if ds_name == "BeyondAIME-100" else h201_models["platt_full"]
        voi_pred = _predict_ridge_voi(cache["feats"], vm)
        p2 = c2.predict(cache["tpcs2"])
        p4 = c4.predict(cache["tpcs4"])
        p8 = c8.predict(cache["tpcs8"])

    return voi_pred, p2, p4, p8


# ---------------------------------------------------------------------------
# Probe 1B: Fixed-Gate + K4->K8 VoI Brake + 5-Seed Random Control
# ---------------------------------------------------------------------------


def _build_items_from_routing_mask(
    cache: dict[str, Any],
    *,
    tag: str,
    stop_at_k4_on_esc: np.ndarray,
    shrink_m: float = 0.0,
) -> tuple[list[TrustworthyItem], list[int]]:
    """Construct flat TrustworthyItem list & k_used list from boolean K4-stop decision on escalated draws."""
    n_perms, n_prob = cache["corr2"].shape
    pids = cache["pids"]
    gids = cache["gids"]

    t1 = cache["gate_t1"]
    t2 = (~t1) & cache["gate_t2"]
    esc = (~t1) & (~t2)
    stop_k4 = esc & stop_at_k4_on_esc
    go_k8 = esc & (~stop_at_k4_on_esc)
    in_k4 = t2 | stop_k4

    has = np.where(t1, cache["has2"], np.where(in_k4, cache["has4"], cache["has8"]))
    corr = np.where(t1, cache["corr2"], np.where(in_k4, cache["corr4"], cache["corr8"]))
    tok = np.where(t1, cache["tok2"], np.where(in_k4, cache["tok4"], cache["tok8"]))
    k_u = np.where(t1, 2, np.where(in_k4, 4, 8))

    s2 = cache["tpcs2"] * (2.0 / (2.0 + shrink_m))
    s4 = cache["tpcs4"] * (4.0 / (4.0 + shrink_m))
    s8 = cache["tpcs8"] * (8.0 / (8.0 + shrink_m))
    conf = np.where(t1, s2, np.where(in_k4, s4, s8))

    items: list[TrustworthyItem] = []
    ks: list[int] = []
    for d_i in range(n_perms):
        for p_i in range(n_prob):
            items.append(
                TrustworthyItem(
                    pids[p_i],
                    gids[p_i],
                    tag,
                    bool(has[d_i, p_i]),
                    bool(corr[d_i, p_i]),
                    float(conf[d_i, p_i]),
                    int(tok[d_i, p_i]),
                )
            )
            ks.append(int(k_u[d_i, p_i]))
    return items, ks


def _build_fixed_items(cache: dict[str, Any], kind: str) -> tuple[list[TrustworthyItem], list[int]]:
    n_perms, n_prob = cache["corr2"].shape
    pids, gids = cache["pids"], cache["gids"]
    if kind == "Fixed_K4_p_adapt":
        has, corr, conf, tok, kv = cache["has4"], cache["corr4"], cache["tpcs4"], cache["tok4"], 4
    elif kind == "Fixed_K8_p_adapt":
        has, corr, conf, tok, kv = cache["has8"], cache["corr8"], cache["tpcs8"], cache["tok8"], 8
    elif kind == "RISC_Add_FixedK4":
        has, corr, conf, tok, kv = cache["ra4_has"], cache["ra4_corr"], cache["ra4_conf"], cache["tok4"], 4
    elif kind == "RISC_Add_FixedK8":
        has, corr, conf, tok, kv = cache["ra8_has"], cache["ra8_corr"], cache["ra8_conf"], cache["tok8"], 8
    else:
        raise ValueError(f"Unknown fixed kind: {kind!r}")

    items: list[TrustworthyItem] = []
    for d_i in range(n_perms):
        for p_i in range(n_prob):
            items.append(
                TrustworthyItem(
                    pids[p_i],
                    gids[p_i],
                    kind,
                    bool(has[d_i, p_i]),
                    bool(corr[d_i, p_i]),
                    float(conf[d_i, p_i]),
                    int(tok[d_i, p_i]),
                )
            )
    return items, [kv] * (n_perms * n_prob)


def _run_probe1b(
    caches: dict[str, dict[str, Any]],
    voi_preds: dict[str, np.ndarray],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate Probe 1B K4->K8 VoI brake strategies + 5-seed matched-budget random control."""
    out: dict[str, Any] = {}
    rand_seeds = [seed + 201 + i for i in range(5)]

    for ds_name in ALL_7_DATASETS:
        c = caches[ds_name]
        n_prob = len(c["pids"])
        vp = voi_preds[ds_name]
        esc_mask = (~c["gate_t1"]) & (~c["gate_t2"])
        n_esc = int(np.sum(esc_mask))

        # Stop-at-K4 masks on escalated draws
        m_none = np.zeros_like(esc_mask)
        m_no_unan = c["is_unan_4"]
        m_disagree = ~c["disagree_gate_pass"]
        m_voi_002 = c["is_unan_4"] | (vp <= 0.02)
        m_voi_000 = c["is_unan_4"] | (vp <= 0.00)

        strat_items: dict[str, list[TrustworthyItem]] = {}
        strat_ks: dict[str, list[int]] = {}
        for nm, mask, shm in (
            ("PACT_1Pass_t0.5", m_none, 0.0),
            ("PACT_Shrink_m0.5", m_none, 0.5),
            ("PACT_Shrink_m1.0", m_none, 1.0),
            ("PACT_NoUnanK8", m_no_unan, 0.0),
            ("PACT_DisagreeGate", m_disagree, 0.0),
            ("PACT_DisagreeGate_Shrink_m0.5", m_disagree, 0.5),
            ("PACT_VoI_Learned_lam0.02", m_voi_002, 0.0),
            ("PACT_VoI_Learned_lam0.00", m_voi_000, 0.0),
        ):
            its, ks = _build_items_from_routing_mask(c, tag=nm, stop_at_k4_on_esc=mask, shrink_m=shm)
            strat_items[nm] = its
            strat_ks[nm] = ks

        for fk in ("Fixed_K4_p_adapt", "Fixed_K8_p_adapt", "RISC_Add_FixedK4"):
            its, ks = _build_fixed_items(c, fk)
            strat_items[fk] = its
            strat_ks[fk] = ks

        summary = {nm: _summarize_selective_draws(strat_items[nm], strat_ks[nm], n_prob, n_perms) for nm in strat_items}

        ctx = _make_shared_bootstrap_context(strat_items["PACT_1Pass_t0.5"], n_problems=n_prob, n_boot=n_boot, seed=seed)
        curves = {
            nm: _precompute_bootstrap_curves(strat_items[nm], ctx, n_problems=n_prob, n_draws=n_perms)
            for nm in (
                "PACT_1Pass_t0.5",
                "PACT_Shrink_m0.5",
                "PACT_NoUnanK8",
                "PACT_DisagreeGate",
                "PACT_DisagreeGate_Shrink_m0.5",
                "PACT_VoI_Learned_lam0.02",
                "PACT_VoI_Learned_lam0.00",
                "Fixed_K4_p_adapt",
            )
        }

        paired_vs_1pass = {
            nm: _paired_diff_from_curves(curves["PACT_1Pass_t0.5"], curves[nm], n_boot)
            for nm in ("PACT_NoUnanK8", "PACT_DisagreeGate", "PACT_DisagreeGate_Shrink_m0.5", "PACT_VoI_Learned_lam0.02", "PACT_VoI_Learned_lam0.00")
        }
        paired_vs_k4 = {
            nm: _paired_diff_from_curves(curves["Fixed_K4_p_adapt"], curves[nm], n_boot)
            for nm in ("PACT_1Pass_t0.5", "PACT_NoUnanK8", "PACT_DisagreeGate", "PACT_DisagreeGate_Shrink_m0.5", "PACT_VoI_Learned_lam0.02")
        }

        # 5-seed matched-budget random K4-stop control for the three Probe 1B mechanisms
        rand_controls: dict[str, Any] = {}
        for nm, mask in (("PACT_NoUnanK8", m_no_unan), ("PACT_DisagreeGate", m_disagree), ("PACT_VoI_Learned_lam0.02", m_voi_002)):
            q_cond = float(np.sum(esc_mask & mask) / max(1, n_esc))
            rand_curves = []
            for s_i, rs in enumerate(rand_seeds):
                rng_r = random.Random(rs)
                rmask = np.zeros_like(esc_mask)
                for d_i in range(n_perms):
                    for p_i in range(n_prob):
                        if esc_mask[d_i, p_i] and rng_r.random() < q_cond:
                            rmask[d_i, p_i] = True
                r_its, _ = _build_items_from_routing_mask(c, tag=f"{nm}_Rand{s_i}", stop_at_k4_on_esc=rmask, shrink_m=0.0)
                rand_curves.append(_precompute_bootstrap_curves(r_its, ctx, n_problems=n_prob, n_draws=n_perms))
            rand_controls[nm] = {
                "q_cond": round(q_cond, 4),
                **_pooled_5seed_stoploss_bootstrap(curves[nm], rand_curves, n_boot=n_boot, seed=seed),
            }

        out[ds_name] = {
            "n_problems": n_prob,
            "summary": summary,
            "paired_vs_PACT_1Pass_t0.5": paired_vs_1pass,
            "paired_vs_Fixed_K4": paired_vs_k4,
            "random_k4_stop_5seed_control": rand_controls,
        }
    return out


# ---------------------------------------------------------------------------
# Probe 1A & Joint Certified-VoI-PACT: LTT-Coupled Sequential Policies
# ---------------------------------------------------------------------------


def _eval_coupled_pact_tau(
    tau: float,
    can_t1: np.ndarray,
    s2: np.ndarray,
    y2: np.ndarray,
    tok2: np.ndarray,
    can_t2: np.ndarray,
    s4: np.ndarray,
    y4: np.ndarray,
    tok4: np.ndarray,
    allow_k8: np.ndarray,
    has8: np.ndarray,
    s8: np.ndarray,
    y8: np.ndarray,
    tok8: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute single-scalar LTT-coupled sequential policy pi_tau vectorially on a 1D slice."""
    exit_t1 = can_t1 & (s2 >= tau)
    exit_t2_acc = (~exit_t1) & can_t2 & (s4 >= tau)
    stop_t2_abs = (~exit_t1) & (~exit_t2_acc) & (~allow_k8)
    go_t3 = (~exit_t1) & (~exit_t2_acc) & allow_k8
    acc_t3 = go_t3 & has8 & (s8 >= tau)

    accepted = exit_t1 | exit_t2_acc | acc_t3
    correct = (exit_t1 & y2) | (exit_t2_acc & y4) | (acc_t3 & y8)
    tokens = np.where(exit_t1, tok2, np.where(exit_t2_acc | stop_t2_abs, tok4, tok8))
    return accepted, correct, tokens


def _calibrate_coupled_pact_ltt(
    can_t1: np.ndarray,
    s2: np.ndarray,
    y2: np.ndarray,
    tok2: np.ndarray,
    can_t2: np.ndarray,
    s4: np.ndarray,
    y4: np.ndarray,
    tok4: np.ndarray,
    allow_k8: np.ndarray,
    has8: np.ndarray,
    s8: np.ndarray,
    y8: np.ndarray,
    tok8: np.ndarray,
    target_risk: float,
    *,
    delta: float = 0.10,
    max_grid_points: int = 40,
) -> dict[str, Any]:
    """Calibrate single-scalar pi_tau via exact Learn-then-Test Clopper-Pearson UCB."""
    pool_scores = np.concatenate([s2[can_t1], s4[can_t2], s8[has8]])
    candidates = sorted({round(float(x), 4) for x in pool_scores})
    if not candidates:
        return {"threshold": 1.01, "cal_coverage": 0.0, "cal_ucb": 1.0}
    if max_grid_points > 0 and len(candidates) > max_grid_points:
        qs = np.quantile(candidates, np.linspace(0.0, 1.0, max_grid_points))
        candidates = sorted({round(float(q), 4) for q in qs})
    alpha_per_test = round(max(1e-6, delta / len(candidates)), 12)
    n_tot = max(1, len(s2))

    # Pick the lowest threshold (highest coverage) in the LTT-certified valid subset {UCB <= alpha}
    best: dict[str, Any] | None = None
    for thr in candidates:
        acc, corr, _ = _eval_coupled_pact_tau(
            thr, can_t1, s2, y2, tok2, can_t2, s4, y4, tok4, allow_k8, has8, s8, y8, tok8
        )
        n_acc = int(np.sum(acc))
        if n_acc == 0:
            continue
        n_err = int(np.sum(acc & (~corr)))
        ucb = _clopper_pearson_upper_cached(n_err, n_acc, alpha_per_test)
        if ucb <= target_risk:
            cov = n_acc / n_tot
            if best is None or cov > best["cal_coverage"] + 1e-12:
                best = {"threshold": thr, "cal_coverage": round(cov, 6), "cal_ucb": round(ucb, 6)}
    if best is None:
        return {"threshold": 1.01, "cal_coverage": 0.0, "cal_ucb": 1.0}
    return best


def _policy_arrays_for_cache(
    policy_name: str,
    c: dict[str, Any],
    p2: np.ndarray,
    p4: np.ndarray,
    p8: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return coupled policy tensors (can_t1, s2, can_t2, s4, allow_k8, s8) for a dataset cache."""
    shape = c["corr2"].shape
    ones = np.ones(shape, dtype=bool)
    if policy_name == "Certified_PACT_1D_m0.0":
        return {
            "can_t1": c["agree_t1"] & c["has2"],
            "s2": c["tpcs2"],
            "can_t2": c["has4"],
            "s4": c["tpcs4"],
            "allow_k8": ones,
            "s8": c["tpcs8"],
        }
    if policy_name == "Certified_PACT_1D_m0.5":
        return {
            "can_t1": c["agree_t1"] & c["has2"],
            "s2": c["tpcs2"] * (2.0 / 2.5),
            "can_t2": c["has4"],
            "s4": c["tpcs4"] * (4.0 / 4.5),
            "allow_k8": ones,
            "s8": c["tpcs8"] * (8.0 / 8.5),
        }
    if policy_name == "Certified_PACT_1D_m1.0":
        return {
            "can_t1": c["agree_t1"] & c["has2"],
            "s2": c["tpcs2"] * (2.0 / 3.0),
            "can_t2": c["has4"],
            "s4": c["tpcs4"] * (4.0 / 5.0),
            "allow_k8": ones,
            "s8": c["tpcs8"] * (8.0 / 9.0),
        }
    if policy_name == "Certified_PACT_VoI_m0.5":
        return {
            "can_t1": c["agree_t1"] & c["has2"],
            "s2": c["tpcs2"] * (2.0 / 2.5),
            "can_t2": c["has4"],
            "s4": c["tpcs4"] * (4.0 / 4.5),
            "allow_k8": c["disagree_gate_pass"],
            "s8": c["tpcs8"] * (8.0 / 8.5),
        }
    if policy_name == "Certified_PACT_VoI_m1.0":
        return {
            "can_t1": c["agree_t1"] & c["has2"],
            "s2": c["tpcs2"] * (2.0 / 3.0),
            "can_t2": c["has4"],
            "s4": c["tpcs4"] * (4.0 / 5.0),
            "allow_k8": c["disagree_gate_pass"],
            "s8": c["tpcs8"] * (8.0 / 9.0),
        }
    if policy_name == "Certified_PACT_CalP":
        return {
            "can_t1": c["agree_t1"] & c["has2"],
            "s2": p2,
            "can_t2": c["has4"],
            "s4": p4,
            "allow_k8": ones,
            "s8": p8,
        }
    if policy_name == "Certified_PACT_CalP_VoI":
        return {
            "can_t1": c["agree_t1"] & c["has2"],
            "s2": p2,
            "can_t2": c["has4"],
            "s4": p4,
            "allow_k8": c["disagree_gate_pass"],
            "s8": p8,
        }
    raise ValueError(f"Unknown coupled policy: {policy_name!r}")


def _run_probe1a_ltt(
    caches: dict[str, dict[str, Any]],
    platt_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Run Probe 1A & Certified-VoI-PACT head-to-head vs RISC and Stage 0 PACT_1Pass under 50/50 LTT & Transfer."""
    coupled_names = (
        "Certified_PACT_1D_m0.0",
        "Certified_PACT_1D_m0.5",
        "Certified_PACT_1D_m1.0",
        "Certified_PACT_VoI_m0.5",
        "Certified_PACT_VoI_m1.0",
        "Certified_PACT_CalP",
        "Certified_PACT_CalP_VoI",
    )
    fixed_names = (
        "PACT_1Pass_t0.5",
        "PACT_Shrink_m0.5",
        "PACT_DisagreeGate_Shrink_m0.5",
        "RISC_Add_FixedK4",
        "RISC_TPCS_FixedK4",
        "RISC_Add_FixedK8",
        "RISC_TPCS_FixedK8",
    )
    all_strats = list(coupled_names) + list(fixed_names)

    pair_specs = (
        ("Cert1D_m0.5_vs_RISC_Add_K4", "RISC_Add_FixedK4", "Certified_PACT_1D_m0.5"),
        ("Cert1D_m0.5_vs_RISC_TPCS_K4", "RISC_TPCS_FixedK4", "Certified_PACT_1D_m0.5"),
        ("Cert1D_m1.0_vs_RISC_Add_K4", "RISC_Add_FixedK4", "Certified_PACT_1D_m1.0"),
        ("Cert1D_m1.0_vs_RISC_TPCS_K4", "RISC_TPCS_FixedK4", "Certified_PACT_1D_m1.0"),
        ("CertVoI_m0.5_vs_RISC_Add_K4", "RISC_Add_FixedK4", "Certified_PACT_VoI_m0.5"),
        ("CertVoI_m0.5_vs_RISC_TPCS_K4", "RISC_TPCS_FixedK4", "Certified_PACT_VoI_m0.5"),
        ("CertVoI_m0.5_vs_RISC_TPCS_K8", "RISC_TPCS_FixedK8", "Certified_PACT_VoI_m0.5"),
        ("CertVoI_m1.0_vs_RISC_Add_K4", "RISC_Add_FixedK4", "Certified_PACT_VoI_m1.0"),
        ("CertVoI_m1.0_vs_RISC_TPCS_K4", "RISC_TPCS_FixedK4", "Certified_PACT_VoI_m1.0"),
        ("CertVoI_m1.0_vs_RISC_TPCS_K8", "RISC_TPCS_FixedK8", "Certified_PACT_VoI_m1.0"),
        ("CertCalP_VoI_vs_RISC_Add_K4", "RISC_Add_FixedK4", "Certified_PACT_CalP_VoI"),
        ("CertCalP_VoI_vs_RISC_TPCS_K4", "RISC_TPCS_FixedK4", "Certified_PACT_CalP_VoI"),
        ("PACT_Shrink05_vs_RISC_Add_K4", "RISC_Add_FixedK4", "PACT_Shrink_m0.5"),
        ("CertVoI_m0.5_vs_PACT_1Pass", "PACT_1Pass_t0.5", "Certified_PACT_VoI_m0.5"),
        ("CertVoI_m1.0_vs_PACT_1Pass", "PACT_1Pass_t0.5", "Certified_PACT_VoI_m1.0"),
    )

    in_dist_ltt: dict[str, Any] = {}
    matched_emp: dict[str, Any] = {}
    h201_transfer_thrs: dict[str, dict[float, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))

    # Pre-build fixed static strategy arrays per dataset
    def _static_arrays(ds_name: str, c: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
        t1 = c["gate_t1"]
        t2 = (~t1) & c["gate_t2"]
        esc = (~t1) & (~t2)
        in_k4_dis = t2 | (esc & (~c["disagree_gate_pass"]))
        has_dis = np.where(t1, c["has2"], np.where(in_k4_dis, c["has4"], c["has8"]))
        corr_dis = np.where(t1, c["corr2"], np.where(in_k4_dis, c["corr4"], c["corr8"]))
        tok_dis = np.where(t1, c["tok2"], np.where(in_k4_dis, c["tok4"], c["tok8"]))
        conf_dis_05 = np.where(
            t1,
            c["tpcs2"] * (2.0 / 2.5),
            np.where(in_k4_dis, c["tpcs4"] * (4.0 / 4.5), c["tpcs8"] * (8.0 / 8.5)),
        )

        has_1p = np.where(t1, c["has2"], np.where(t2, c["has4"], c["has8"]))
        corr_1p = np.where(t1, c["corr2"], np.where(t2, c["corr4"], c["corr8"]))
        tok_1p = np.where(t1, c["tok2"], np.where(t2, c["tok4"], c["tok8"]))
        conf_1p = np.where(t1, c["tpcs2"], np.where(t2, c["tpcs4"], c["tpcs8"]))
        conf_1p_05 = np.where(
            t1,
            c["tpcs2"] * (2.0 / 2.5),
            np.where(t2, c["tpcs4"] * (4.0 / 4.5), c["tpcs8"] * (8.0 / 8.5)),
        )
        return {
            "PACT_1Pass_t0.5": {"has": has_1p, "corr": corr_1p, "conf": conf_1p, "tok": tok_1p},
            "PACT_Shrink_m0.5": {"has": has_1p, "corr": corr_1p, "conf": conf_1p_05, "tok": tok_1p},
            "PACT_DisagreeGate_Shrink_m0.5": {"has": has_dis, "corr": corr_dis, "conf": conf_dis_05, "tok": tok_dis},
            "RISC_Add_FixedK4": {"has": c["ra4_has"], "corr": c["ra4_corr"], "conf": c["ra4_conf"], "tok": c["tok4"]},
            "RISC_TPCS_FixedK4": {"has": c["has4"], "corr": c["corr4"], "conf": c["tpcs4"], "tok": c["tok4"]},
            "RISC_Add_FixedK8": {"has": c["ra8_has"], "corr": c["ra8_corr"], "conf": c["ra8_conf"], "tok": c["tok8"]},
            "RISC_TPCS_FixedK8": {"has": c["has8"], "corr": c["corr8"], "conf": c["tpcs8"], "tok": c["tok8"]},
        }

    for ds_name in ALL_7_DATASETS:
        c = caches[ds_name]
        n_prob = len(c["pids"])
        all_gids = c["gids"]
        cal_gids, eval_gids = _split_group_ids_50_50(all_gids)
        cal_set = set(cal_gids)
        cal_pos = [i for i, g in enumerate(all_gids) if g in cal_set]
        eval_pos = [i for i, g in enumerate(all_gids) if g not in cal_set]

        eval_gids_u, eval_g2c, w_eval_g = _group_bootstrap_weights_from_gids([all_gids[i] for i in eval_pos], n_boot=n_boot, seed=seed)
        eval_item_w = w_eval_g[:, np.asarray([eval_g2c[all_gids[i]] for i in eval_pos], dtype=np.int64)]
        eval_tot_w = np.sum(eval_item_w, axis=1).astype(np.float64)

        full_gids_u, full_g2c, w_full_g = _group_bootstrap_weights_from_gids(all_gids, n_boot=n_boot, seed=seed)
        full_item_w = w_full_g[:, np.asarray([full_g2c[g] for g in all_gids], dtype=np.int64)]
        full_tot_w = np.sum(full_item_w, axis=1).astype(np.float64)

        p2, p4, p8 = platt_scores[ds_name]
        pol_tensors = {pn: _policy_arrays_for_cache(pn, c, p2, p4, p8) for pn in coupled_names}
        stat_arrs = _static_arrays(ds_name, c)

        # (a) 50/50 Group-Isolated LTT
        ds_ltt: dict[str, Any] = {"n_problems": n_prob, "n_cal_groups": len(cal_gids), "n_eval_groups": len(eval_gids_u), "by_alpha": {}}
        for alpha in RISK_ALPHAS_LTT:
            ak = f"{alpha:.2f}"
            rows: dict[str, Any] = {}
            cov_b_map: dict[str, np.ndarray] = {}
            tok_b_map: dict[str, np.ndarray] = {}
            cov_obs_map: dict[str, float] = {}
            tok_obs_map: dict[str, float] = {}

            for pn in coupled_names:
                pt = pol_tensors[pn]
                covs, risks, ctrls, thrs, toks = [], [], [], [], []
                b_cov = np.zeros(n_boot, dtype=np.float64)
                b_tok = np.zeros(n_boot, dtype=np.float64)

                for d_i in range(n_perms):
                    cal_res = _calibrate_ltt_fast_coupled_helper(pt, c, d_i, cal_pos, alpha)
                    thr = float(cal_res["threshold"])
                    thrs.append(thr)
                    if ds_name == "Hard-201" and alpha in RISK_ALPHAS_TRANSFER:
                        full_cal = _calibrate_ltt_fast_coupled_helper(pt, c, d_i, list(range(n_prob)), alpha)
                        h201_transfer_thrs[pn][alpha].append(float(full_cal["threshold"]))

                    acc_d, corr_d, tok_d = _eval_coupled_pact_tau(
                        thr,
                        pt["can_t1"][d_i, eval_pos],
                        pt["s2"][d_i, eval_pos],
                        c["corr2"][d_i, eval_pos],
                        c["tok2"][d_i, eval_pos],
                        pt["can_t2"][d_i, eval_pos],
                        pt["s4"][d_i, eval_pos],
                        c["corr4"][d_i, eval_pos],
                        c["tok4"][d_i, eval_pos],
                        pt["allow_k8"][d_i, eval_pos],
                        c["has8"][d_i, eval_pos],
                        pt["s8"][d_i, eval_pos],
                        c["corr8"][d_i, eval_pos],
                        c["tok8"][d_i, eval_pos],
                    )
                    acc_f = acc_d.astype(np.float64)
                    n_acc = float(np.sum(acc_f))
                    n_err = float(np.sum(acc_d & (~corr_d)))
                    cov_d = n_acc / max(1, len(eval_pos))
                    r_d = (n_err / n_acc) if n_acc > 0 else 0.0
                    covs.append(cov_d)
                    risks.append(r_d)
                    ctrls.append(r_d <= alpha + 1e-12)
                    toks.append(float(np.mean(tok_d)))
                    b_cov += (eval_item_w @ acc_f) / np.maximum(1.0, eval_tot_w)
                    b_tok += (eval_item_w @ tok_d) / np.maximum(1.0, eval_tot_w)

                cov_obs_map[pn] = float(np.mean(covs))
                tok_obs_map[pn] = float(np.mean(toks))
                cov_b_map[pn] = b_cov / float(n_perms)
                tok_b_map[pn] = b_tok / float(n_perms)
                rows[pn] = {
                    "mean_threshold": round(float(np.mean(thrs)), 4),
                    "mean_coverage": round(cov_obs_map[pn], 4),
                    "mean_emp_risk": round(float(np.mean(risks)), 5),
                    "risk_control_rate": round(float(np.mean(ctrls)), 4),
                    "avg_tok": round(tok_obs_map[pn], 1),
                }

            for fn in fixed_names:
                sa = stat_arrs[fn]
                covs, risks, ctrls, thrs, toks = [], [], [], [], []
                b_cov = np.zeros(n_boot, dtype=np.float64)
                b_tok = np.zeros(n_boot, dtype=np.float64)

                for d_i in range(n_perms):
                    cal_res = _calibrate_ltt_fast(
                        sa["conf"][d_i, cal_pos],
                        sa["has"][d_i, cal_pos],
                        sa["corr"][d_i, cal_pos],
                        alpha,
                        delta=0.10,
                        max_grid_points=40,
                    )
                    thr = float(cal_res["threshold"])
                    thrs.append(thr)
                    if ds_name == "Hard-201" and alpha in RISK_ALPHAS_TRANSFER:
                        full_cal = _calibrate_ltt_fast(
                            sa["conf"][d_i], sa["has"][d_i], sa["corr"][d_i], alpha, delta=0.10, max_grid_points=40
                        )
                        h201_transfer_thrs[fn][alpha].append(float(full_cal["threshold"]))

                    ev_acc = sa["has"][d_i, eval_pos] & (sa["conf"][d_i, eval_pos] >= thr)
                    ev_corr = sa["corr"][d_i, eval_pos]
                    ev_tok = sa["tok"][d_i, eval_pos]
                    acc_f = ev_acc.astype(np.float64)
                    n_acc = float(np.sum(acc_f))
                    n_err = float(np.sum(ev_acc & (~ev_corr)))
                    cov_d = n_acc / max(1, len(eval_pos))
                    r_d = (n_err / n_acc) if n_acc > 0 else 0.0
                    covs.append(cov_d)
                    risks.append(r_d)
                    ctrls.append(r_d <= alpha + 1e-12)
                    toks.append(float(np.mean(ev_tok)))
                    b_cov += (eval_item_w @ acc_f) / np.maximum(1.0, eval_tot_w)
                    b_tok += (eval_item_w @ ev_tok) / np.maximum(1.0, eval_tot_w)

                cov_obs_map[fn] = float(np.mean(covs))
                tok_obs_map[fn] = float(np.mean(toks))
                cov_b_map[fn] = b_cov / float(n_perms)
                tok_b_map[fn] = b_tok / float(n_perms)
                rows[fn] = {
                    "mean_threshold": round(float(np.mean(thrs)), 4),
                    "mean_coverage": round(cov_obs_map[fn], 4),
                    "mean_emp_risk": round(float(np.mean(risks)), 5),
                    "risk_control_rate": round(float(np.mean(ctrls)), 4),
                    "avg_tok": round(tok_obs_map[fn], 1),
                }

            paired_ltt: dict[str, Any] = {}
            for pname, ref_s, foc_s in pair_specs:
                paired_ltt[pname] = {
                    "delta_coverage": _summarize_bootstrap_diff(
                        cov_obs_map[foc_s] - cov_obs_map[ref_s], cov_b_map[foc_s] - cov_b_map[ref_s], n_boot
                    ),
                    "delta_tokens": _summarize_bootstrap_diff(
                        tok_obs_map[foc_s] - tok_obs_map[ref_s], tok_b_map[foc_s] - tok_b_map[ref_s], n_boot
                    ),
                }
            ds_ltt["by_alpha"][ak] = {"strategies": rows, "paired": paired_ltt}
        in_dist_ltt[ds_name] = ds_ltt

        # (c) Matched-Empirical-Risk Coverage on static & shrinkage strategies
        emp_strats = ("PACT_1Pass_t0.5", "PACT_Shrink_m0.5", "PACT_DisagreeGate_Shrink_m0.5", "RISC_Add_FixedK4", "RISC_TPCS_FixedK4")
        ds_emp: dict[str, Any] = {"n_problems": n_prob, "by_alpha": {}}
        emp_obs_cov: dict[str, dict[float, list[float]]] = {sn: {a: [] for a in RISK_ALPHAS_EMP} for sn in emp_strats}
        emp_obs_tok: dict[str, list[float]] = {sn: [] for sn in emp_strats}
        emp_boot_cov: dict[str, dict[float, np.ndarray]] = {sn: {a: np.zeros(n_boot, dtype=np.float64) for a in RISK_ALPHAS_EMP} for sn in emp_strats}
        emp_boot_tok: dict[str, np.ndarray] = {sn: np.zeros(n_boot, dtype=np.float64) for sn in emp_strats}

        for sn in emp_strats:
            sa = stat_arrs[sn]
            for d_i in range(n_perms):
                errs_d = 1.0 - sa["corr"][d_i].astype(np.float64)
                emp_obs_tok[sn].append(float(np.mean(sa["tok"][d_i])))
                for alpha in RISK_ALPHAS_EMP:
                    mc, _ = _max_cov_at_emp_risk_single(sa["has"][d_i], sa["conf"][d_i], errs_d, alpha)
                    emp_obs_cov[sn][alpha].append(mc)
                emp_boot_tok[sn] += (full_item_w @ sa["tok"][d_i]) / np.maximum(1.0, full_tot_w)
                mc_map = _max_cov_at_emp_risk_batch_multi(sa["has"][d_i], sa["conf"][d_i], errs_d, full_item_w, RISK_ALPHAS_EMP)
                for alpha, mcb in mc_map.items():
                    emp_boot_cov[sn][alpha] += mcb

        for alpha in RISK_ALPHAS_EMP:
            ak = f"{alpha:.2f}"
            erows = {
                sn: {
                    "max_coverage_at_risk": round(float(np.mean(emp_obs_cov[sn][alpha])), 4),
                    "avg_tok": round(float(np.mean(emp_obs_tok[sn])), 1),
                }
                for sn in emp_strats
            }
            epaired = {}
            for pname, ref_s, foc_s in (
                ("PACT_Shrink05_vs_RISC_Add_K4", "RISC_Add_FixedK4", "PACT_Shrink_m0.5"),
                ("PACT_DisagreeShrink05_vs_RISC_Add_K4", "RISC_Add_FixedK4", "PACT_DisagreeGate_Shrink_m0.5"),
                ("PACT_DisagreeShrink05_vs_RISC_TPCS_K4", "RISC_TPCS_FixedK4", "PACT_DisagreeGate_Shrink_m0.5"),
            ):
                epaired[pname] = {
                    "delta_coverage": _summarize_bootstrap_diff(
                        float(np.mean(emp_obs_cov[foc_s][alpha]) - np.mean(emp_obs_cov[ref_s][alpha])),
                        (emp_boot_cov[foc_s][alpha] - emp_boot_cov[ref_s][alpha]) / float(n_perms),
                        n_boot,
                    ),
                    "delta_tokens": _summarize_bootstrap_diff(
                        float(np.mean(emp_obs_tok[foc_s]) - np.mean(emp_obs_tok[ref_s])),
                        (emp_boot_tok[foc_s] - emp_boot_tok[ref_s]) / float(n_perms),
                        n_boot,
                    ),
                }
            ds_emp["by_alpha"][ak] = {"strategies": erows, "paired": epaired}
        matched_emp[ds_name] = ds_emp

    # (b) Hard-201 -> Target LTT Transfer
    transfer_ltt: dict[str, Any] = {}
    for ds_name in ALL_7_DATASETS:
        if ds_name == "Hard-201":
            continue
        c = caches[ds_name]
        p2, p4, p8 = platt_scores[ds_name]
        pol_tensors = {pn: _policy_arrays_for_cache(pn, c, p2, p4, p8) for pn in coupled_names}
        stat_arrs = _static_arrays(ds_name, c)
        n_prob = len(c["pids"])
        ds_t: dict[str, Any] = {}
        for alpha in RISK_ALPHAS_TRANSFER:
            ak = f"{alpha:.2f}"
            row_m: dict[str, Any] = {}
            for pn in coupled_names:
                pt = pol_tensors[pn]
                thrs = h201_transfer_thrs[pn][alpha]
                covs, risks, ctrls, toks = [], [], [], []
                for d_i in range(n_perms):
                    thr = thrs[d_i]
                    acc_d, corr_d, tok_d = _eval_coupled_pact_tau(
                        thr,
                        pt["can_t1"][d_i],
                        pt["s2"][d_i],
                        c["corr2"][d_i],
                        c["tok2"][d_i],
                        pt["can_t2"][d_i],
                        pt["s4"][d_i],
                        c["corr4"][d_i],
                        c["tok4"][d_i],
                        pt["allow_k8"][d_i],
                        c["has8"][d_i],
                        pt["s8"][d_i],
                        c["corr8"][d_i],
                        c["tok8"][d_i],
                    )
                    n_acc = int(np.sum(acc_d))
                    n_err = int(np.sum(acc_d & (~corr_d)))
                    r_d = (n_err / n_acc) if n_acc > 0 else 0.0
                    covs.append(n_acc / n_prob)
                    risks.append(r_d)
                    ctrls.append(r_d <= alpha + 1e-12)
                    toks.append(float(np.mean(tok_d)))
                row_m[pn] = {
                    "mean_h201_thr": round(float(np.mean(thrs)), 4),
                    "mean_coverage": round(float(np.mean(covs)), 4),
                    "mean_emp_risk": round(float(np.mean(risks)), 5),
                    "risk_control_rate": round(float(np.mean(ctrls)), 4),
                    "avg_tok": round(float(np.mean(toks)), 1),
                }
            for fn in ("PACT_1Pass_t0.5", "RISC_Add_FixedK4", "RISC_TPCS_FixedK4"):
                sa = stat_arrs[fn]
                thrs = h201_transfer_thrs[fn][alpha]
                covs, risks, ctrls, toks = [], [], [], []
                for d_i in range(n_perms):
                    thr = thrs[d_i]
                    acc_d = sa["has"][d_i] & (sa["conf"][d_i] >= thr)
                    n_acc = int(np.sum(acc_d))
                    n_err = int(np.sum(acc_d & (~sa["corr"][d_i])))
                    r_d = (n_err / n_acc) if n_acc > 0 else 0.0
                    covs.append(n_acc / n_prob)
                    risks.append(r_d)
                    ctrls.append(r_d <= alpha + 1e-12)
                    toks.append(float(np.mean(sa["tok"][d_i])))
                row_m[fn] = {
                    "mean_h201_thr": round(float(np.mean(thrs)), 4),
                    "mean_coverage": round(float(np.mean(covs)), 4),
                    "mean_emp_risk": round(float(np.mean(risks)), 5),
                    "risk_control_rate": round(float(np.mean(ctrls)), 4),
                    "avg_tok": round(float(np.mean(toks)), 1),
                }
            ds_t[ak] = row_m
        transfer_ltt[ds_name] = ds_t

    return {
        "in_dist_ltt_50_50": in_dist_ltt,
        "matched_empirical_risk_coverage": matched_emp,
        "hard201_to_target_ltt_transfer": transfer_ltt,
    }


def _calibrate_ltt_fast_coupled_helper(
    pt: dict[str, np.ndarray],
    c: dict[str, Any],
    d_i: int,
    pos: list[int],
    alpha: float,
) -> dict[str, Any]:
    return _calibrate_coupled_pact_ltt(
        pt["can_t1"][d_i, pos],
        pt["s2"][d_i, pos],
        c["corr2"][d_i, pos],
        c["tok2"][d_i, pos],
        pt["can_t2"][d_i, pos],
        pt["s4"][d_i, pos],
        c["corr4"][d_i, pos],
        c["tok4"][d_i, pos],
        pt["allow_k8"][d_i, pos],
        c["has8"][d_i, pos],
        pt["s8"][d_i, pos],
        c["corr8"][d_i, pos],
        c["tok8"][d_i, pos],
        alpha,
        delta=0.10,
        max_grid_points=40,
    )


# ---------------------------------------------------------------------------
# Stage 1 Hard Gates & Decision Matrix
# ---------------------------------------------------------------------------


def _evaluate_stage1_gates(report: dict[str, Any]) -> dict[str, Any]:
    p1a = report["probe1a_ltt"]
    p1b = report["probe1b_voi"]
    ltt = p1a["in_dist_ltt_50_50"]

    # Gate 1A: check each candidate coupled policy on 50/50 LTT vs RISC_Add_FixedK4 & RISC_TPCS_FixedK4
    candidates = (
        "Certified_PACT_1D_m0.5",
        "Certified_PACT_1D_m1.0",
        "Certified_PACT_VoI_m0.5",
        "Certified_PACT_VoI_m1.0",
        "Certified_PACT_CalP_VoI",
    )
    pair_map = {
        "Certified_PACT_1D_m0.5": ("Cert1D_m0.5_vs_RISC_Add_K4", "Cert1D_m0.5_vs_RISC_TPCS_K4"),
        "Certified_PACT_1D_m1.0": ("Cert1D_m1.0_vs_RISC_Add_K4", "Cert1D_m1.0_vs_RISC_TPCS_K4"),
        "Certified_PACT_VoI_m0.5": ("CertVoI_m0.5_vs_RISC_Add_K4", "CertVoI_m0.5_vs_RISC_TPCS_K4"),
        "Certified_PACT_VoI_m1.0": ("CertVoI_m1.0_vs_RISC_Add_K4", "CertVoI_m1.0_vs_RISC_TPCS_K4"),
        "Certified_PACT_CalP_VoI": ("CertCalP_VoI_vs_RISC_Add_K4", "CertCalP_VoI_vs_RISC_TPCS_K4"),
    }
    cand_eval: dict[str, Any] = {}
    for cn in candidates:
        p_add, p_tpcs = pair_map[cn]
        h201_dc = ltt["Hard-201"]["by_alpha"]["0.10"]["paired"][p_add]["delta_coverage"]
        f200_dc = ltt["frozen200"]["by_alpha"]["0.10"]["paired"][p_add]["delta_coverage"]
        sig_wins_add = []
        sig_wins_tpcs = []
        min_ctrl_rate = 1.0
        for ds_name in ALL_7_DATASETS:
            for ak in ("0.05", "0.08", "0.10", "0.15"):
                blk = ltt[ds_name]["by_alpha"][ak]
                cr = blk["strategies"][cn]["risk_control_rate"]
                if cr < min_ctrl_rate:
                    min_ctrl_rate = cr
                d1 = blk["paired"][p_add]["delta_coverage"]
                if d1["diff_B_minus_A"] >= 0.02 and d1["p_value"] < 0.05:
                    sig_wins_add.append(f"{ds_name}@{ak}({d1['diff_B_minus_A']*100:+.1f}pp)")
                d2 = blk["paired"][p_tpcs]["delta_coverage"]
                if d2["diff_B_minus_A"] >= 0.02 and d2["p_value"] < 0.05:
                    sig_wins_tpcs.append(f"{ds_name}@{ak}({d2['diff_B_minus_A']*100:+.1f}pp)")
        reversed_tail = (h201_dc["diff_B_minus_A"] > -0.01) and (f200_dc["diff_B_minus_A"] > -0.01)
        cand_eval[cn] = {
            "hard201_a010_dcov_vs_risc_add": h201_dc,
            "frozen200_a010_dcov_vs_risc_add": f200_dc,
            "reversed_stage0_tail_poisoning": reversed_tail,
            "min_risk_control_rate": round(min_ctrl_rate, 4),
            "sig_wins_vs_risc_add": sig_wins_add,
            "sig_wins_vs_risc_tpcs": sig_wins_tpcs,
        }

    # Best 1A candidate by sig wins vs RISC_Add
    best_1a = max(candidates, key=lambda c: (len(cand_eval[c]["sig_wins_vs_risc_add"]), cand_eval[c]["hard201_a010_dcov_vs_risc_add"]["diff_B_minus_A"]))
    b1a = cand_eval[best_1a]
    if b1a["reversed_stage0_tail_poisoning"] and b1a["min_risk_control_rate"] >= 0.90 and len(b1a["sig_wins_vs_risc_add"]) >= 3:
        g1a_status = "PASS"
    elif b1a["reversed_stage0_tail_poisoning"] or len(b1a["sig_wins_vs_risc_add"]) >= 2:
        g1a_status = "WARNING"
    else:
        g1a_status = "FAIL"

    # Gate 1B: check Probe 1B variants
    p1b_eval: dict[str, Any] = {}
    for vn in ("PACT_NoUnanK8", "PACT_DisagreeGate", "PACT_VoI_Learned_lam0.02"):
        h2_p = p1b["Hard-201"]["paired_vs_PACT_1Pass_t0.5"][vn]
        ba_p = p1b["BeyondAIME-100"]["paired_vs_PACT_1Pass_t0.5"][vn]
        dm_tok = p1b["BlindDeepMath-100"]["summary"][vn]["avg_tok"]
        gp_dtok = p1b["GPQA-Diamond"]["paired_vs_PACT_1Pass_t0.5"][vn]["tokens"]["diff_B_minus_A"]
        no_hard_reg = (
            h2_p["acc"]["diff_B_minus_A"] >= -0.005
            and h2_p["risk_at_80"]["diff_B_minus_A"] <= 0.003
            and ba_p["acc"]["diff_B_minus_A"] >= -0.005
        )
        rand_wins = []
        for ds_name in ALL_7_DATASETS:
            rc = p1b[ds_name]["random_k4_stop_5seed_control"][vn]["sl_minus_5seed_mean"]
            if (rc["acc"]["diff_B_minus_A"] > 0 and rc["acc"]["p_value"] < 0.05) or (
                rc["risk_at_80"]["diff_B_minus_A"] < 0 and rc["risk_at_80"]["p_value"] < 0.05
            ):
                rand_wins.append(ds_name)
        p1b_eval[vn] = {
            "no_hard_regression": no_hard_reg,
            "blind_dm100_avg_tok": dm_tok,
            "gpqa_delta_tok_vs_1pass": gp_dtok,
            "sig_beats_5seed_random_stop_sets": rand_wins,
        }

    best_1b = max(
        p1b_eval.keys(),
        key=lambda v: (
            int(p1b_eval[v]["no_hard_regression"]),
            len(p1b_eval[v]["sig_beats_5seed_random_stop_sets"]),
            -p1b_eval[v]["blind_dm100_avg_tok"],
        ),
    )
    b1b = p1b_eval[best_1b]
    if b1b["no_hard_regression"] and b1b["blind_dm100_avg_tok"] <= 42000 and b1b["gpqa_delta_tok_vs_1pass"] <= -15000 and len(b1b["sig_beats_5seed_random_stop_sets"]) >= 2:
        g1b_status = "PASS"
    elif b1b["no_hard_regression"] and (b1b["blind_dm100_avg_tok"] <= 45000 or len(b1b["sig_beats_5seed_random_stop_sets"]) >= 1):
        g1b_status = "WARNING"
    else:
        g1b_status = "FAIL"

    if g1a_status == "PASS" and g1b_status == "PASS":
        regime_rec = "Regime_A_Strong_Method (Certified-VoI-PACT breaks RISC & BlindDM counterexample)"
    elif g1a_status in ("PASS", "WARNING") or g1b_status in ("PASS", "WARNING"):
        regime_rec = "Regime_B_Method_Plus_Scaling_Laws (strong targeted wins + Scaling Regime boundary)"
    else:
        regime_rec = "Regime_C_Analysis_Discovery (pivot to empirical audit & discovery track)"

    return {
        "Gate_1A_LTT_Coupled_vs_RISC": {"status": g1a_status, "best_policy": best_1a, "candidates": cand_eval},
        "Gate_1B_VoI_K4_Brake": {"status": g1b_status, "best_variant": best_1b, "variants": p1b_eval},
        "Stage3_Decision_Recommendation": regime_rec,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    g = report["stage1_gates"]
    g1a = g["Gate_1A_LTT_Coupled_vs_RISC"]
    g1b = g["Gate_1B_VoI_K4_Brake"]
    b1a = g1a["candidates"][g1a["best_policy"]]
    b1b = g1b["variants"][g1b["best_variant"]]

    lines = [
        "# PACT Stage 1 轻量机制探针成绩单（Probe 1A + Probe 1B · 0 API / 0 GPU）",
        "",
        f"- **评测口径**：`n_perms={report['n_perms']}` × 簇 Bootstrap `n_boot={report['n_boot']}`（`seed={report['seed']}`）· 总耗时 `{report['elapsed_s']}s`",
        f"- **严格防泄漏**：VoI 岭回归与 Per-K Platt 校准器全部仅在 `Hard-201` 拟合（`Hard-201` 用 5-fold OOF、`BeyondAIME-100` 用非 BeyondAIME 101 题、其余 5 集零调参迁移）；`results/track2-frozen200/` 只读未改。",
        "",
        "## 0. Stage 1 硬门禁总成绩单与投稿路线决断",
        "",
        "| 门禁项目 | 判定 | 最优方案与关键实测结果 |",
        "| :--- | :---: | :--- |",
        f"| **Gate 1A · LTT 耦合校准 vs RISC** | **{g1a['status']}** | 最优 `{g1a['best_policy']}`：尾部逆转=`{b1a['reversed_stage0_tail_poisoning']}`（`Hard-201@0.10` ΔCov=`{b1a['hard201_a010_dcov_vs_risc_add']['diff_B_minus_A']*100:+.1f}pp`、`frozen200@0.10` ΔCov=`{b1a['frozen200_a010_dcov_vs_risc_add']['diff_B_minus_A']*100:+.1f}pp`），最低风险控制率=`{b1a['min_risk_control_rate']*100:.1f}%`，相对 `RISC_Add_K4` 显著胜场 `{len(b1a['sig_wins_vs_risc_add'])}` 项 |",
        f"| **Gate 1B · K4→K8 VoI 刹车 + 5-Seed 对照** | **{g1b['status']}** | 最优 `{g1b['best_variant']}`：高难无回退=`{b1b['no_hard_regression']}`，`BlindDM-100` AvgTok=`{b1b['blind_dm100_avg_tok']:,.0f}`，`GPQA` ΔTok=`{b1b['gpqa_delta_tok_vs_1pass']:+,.0f}`，显著击败 5-Seed 随机停集数=`{len(b1b['sig_beats_5seed_random_stop_sets'])}/7` ({', '.join(b1b['sig_beats_5seed_random_stop_sets']) or 'none'}) |",
        f"| **Stage 3 投稿格局建议** | — | **`{g['Stage3_Decision_Recommendation']}`** |",
        "",
        "---",
        "",
        "## 1. Probe 1B · Prefix-Causal $K=4 \\to K=8$ VoI 刹车路由器（与原 `PACT-1Pass` 及 `Fixed K4` 对比）",
        "",
        "### 1A. 7 集总体指标对比（`PACT_1Pass` vs `NoUnanK8` vs `DisagreeGate` vs `VoI_Learned` vs `Fixed_K4`）",
        "",
        "| Dataset | Strategy | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | ΔAcc vs 1Pass (p) | ΔR@80 vs 1Pass (p) | ΔR@80 vs K4 (p) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |",
    ]

    p1b = report["probe1b_voi"]
    for ds_name in ALL_7_DATASETS:
        ds_o = p1b[ds_name]
        s = ds_o["summary"]
        for sn in ("PACT_1Pass_t0.5", "PACT_Shrink_m0.5", "PACT_NoUnanK8", "PACT_DisagreeGate", "PACT_DisagreeGate_Shrink_m0.5", "PACT_VoI_Learned_lam0.02", "Fixed_K4_p_adapt"):
            r = s[sn]
            p1p = ds_o["paired_vs_PACT_1Pass_t0.5"].get(sn)
            pk4 = ds_o["paired_vs_Fixed_K4"].get(sn)
            d_acc_s = f"{p1p['acc']['diff_B_minus_A']*100:+.2f}pp ({p1p['acc']['p_value_display']})" if p1p else "—"
            d_r1p_s = f"{p1p['risk_at_80']['diff_B_minus_A']*100:+.2f}pp ({p1p['risk_at_80']['p_value_display']})" if p1p else "—"
            d_rk4_s = f"{pk4['risk_at_80']['diff_B_minus_A']*100:+.2f}pp ({pk4['risk_at_80']['p_value_display']})" if pk4 else "—"
            lines.append(
                f"| {ds_name} | `{sn}` | {r['avg_tok']:,.0f} | {r['acc']*100:.2f}% | {r['aurc']:.5f} | {r['risk_at_coverage']['0.80']*100:.2f}% | {d_acc_s} | {d_r1p_s} | {d_rk4_s} |"
            )

    lines.extend(
        [
            "",
            "### 1B. Probe 1B vs 5-Seed Matched-Budget Random Stop-at-K4（全方差检验）",
            "",
            "| Dataset | Probe 1B Variant | q_cond | ΔAcc vs 5-Seed Mean [CI] (p) | ΔRisk@80% vs 5-Seed Mean [CI] (p) | ΔAURC vs 5-Seed Mean (p) | 含种子方差 Acc p |",
            "| :--- | :--- | :---: | :--- | :--- | :--- | :---: |",
        ]
    )
    for ds_name in ALL_7_DATASETS:
        rcs = p1b[ds_name]["random_k4_stop_5seed_control"]
        for vn in ("PACT_NoUnanK8", "PACT_DisagreeGate", "PACT_VoI_Learned_lam0.02"):
            rc = rcs[vn]
            m = rc["sl_minus_5seed_mean"]
            v = rc["sl_minus_random_seed_with_seed_var"]
            lines.append(
                f"| {ds_name} | `{vn}` | {rc['q_cond']*100:.1f}% "
                f"| {m['acc']['diff_B_minus_A']*100:+.2f}pp [{m['acc']['ci_low']*100:+.2f}, {m['acc']['ci_high']*100:+.2f}] ({m['acc']['p_value_display']}) "
                f"| {m['risk_at_80']['diff_B_minus_A']*100:+.2f}pp [{m['risk_at_80']['ci_low']*100:+.2f}, {m['risk_at_80']['ci_high']*100:+.2f}] ({m['risk_at_80']['p_value_display']}) "
                f"| {m['aurc']['diff_B_minus_A']:+.5f} ({m['aurc']['p_value_display']}) "
                f"| {v['acc']['p_value_display']} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Probe 1A & `Certified-VoI-PACT` · 同分布 50/50 LTT 端到端对决 RISC（`α=0.08 / 0.10 / 0.15`）",
            "",
            "| Dataset | α | `PACT_1Pass` Cov (Tok) | `CertVoI_m0.5` Cov (Risk / Ctrl / Tok) | `Cert1D_m1.0` Cov (Risk / Ctrl / Tok) | `CertVoI_m1.0` Cov (Risk / Ctrl / Tok) | `RISC_Add_K4` Cov (Tok) | `RISC_TPCS_K8` Cov (Tok) | ΔCov CertVoI_m1.0 − RISC_Add_K4 (p) | ΔCov CertVoI_m1.0 − RISC_TPCS_K8 (p) / ΔTok |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    ltt = report["probe1a_ltt"]["in_dist_ltt_50_50"]
    for ds_name in ALL_7_DATASETS:
        for ak in ("0.08", "0.10", "0.15"):
            blk = ltt[ds_name]["by_alpha"][ak]
            s = blk["strategies"]
            p0 = s["PACT_1Pass_t0.5"]
            cv05 = s["Certified_PACT_VoI_m0.5"]
            c10 = s["Certified_PACT_1D_m1.0"]
            cv10 = s["Certified_PACT_VoI_m1.0"]
            ra4 = s["RISC_Add_FixedK4"]
            rt8 = s["RISC_TPCS_FixedK8"]
            d_add = blk["paired"]["CertVoI_m1.0_vs_RISC_Add_K4"]["delta_coverage"]
            d_k8c = blk["paired"]["CertVoI_m1.0_vs_RISC_TPCS_K8"]["delta_coverage"]
            d_k8t = blk["paired"]["CertVoI_m1.0_vs_RISC_TPCS_K8"]["delta_tokens"]
            lines.append(
                f"| {ds_name} | {ak} | {p0['mean_coverage']*100:.1f}% ({p0['avg_tok']:,.0f}) "
                f"| {cv05['mean_coverage']*100:.1f}% ({cv05['mean_emp_risk']*100:.1f}% / {cv05['risk_control_rate']*100:.0f}% / {cv05['avg_tok']:,.0f}) "
                f"| {c10['mean_coverage']*100:.1f}% ({c10['mean_emp_risk']*100:.1f}% / {c10['risk_control_rate']*100:.0f}% / {c10['avg_tok']:,.0f}) "
                f"| **{cv10['mean_coverage']*100:.1f}%** ({cv10['mean_emp_risk']*100:.1f}% / {cv10['risk_control_rate']*100:.0f}% / {cv10['avg_tok']:,.0f}) "
                f"| {ra4['mean_coverage']*100:.1f}% ({ra4['avg_tok']:,.0f}) "
                f"| {rt8['mean_coverage']*100:.1f}% ({rt8['avg_tok']:,.0f}) "
                f"| **{d_add['diff_B_minus_A']*100:+.1f}pp** ({d_add['p_value_display']}) "
                f"| {d_k8c['diff_B_minus_A']*100:+.1f}pp ({d_k8c['p_value_display']}) / {d_k8t['diff_B_minus_A']:+,.0f} |"
            )

    lines.extend(
        [
            "",
            "### 2B. `Hard-201 → Target` 零调参 LTT 迁移（`α=0.05 / 0.10`）",
            "",
            "| Dataset | α | `PACT_1Pass` Cov (Risk / Tok) | `CertVoI_m0.5` Cov (Risk / Ctrl / Tok) | `Cert1D_m1.0` Cov (Risk / Ctrl / Tok) | `CertVoI_m1.0` Cov (Risk / Ctrl / Tok) | `RISC_Add_K4` Cov (Risk / Tok) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    tr = report["probe1a_ltt"]["hard201_to_target_ltt_transfer"]
    for ds_name in ALL_7_DATASETS:
        if ds_name == "Hard-201":
            continue
        for ak in ("0.05", "0.10"):
            s = tr[ds_name][ak]
            p0, cv05, c10, cv10, ra4 = (
                s["PACT_1Pass_t0.5"],
                s["Certified_PACT_VoI_m0.5"],
                s["Certified_PACT_1D_m1.0"],
                s["Certified_PACT_VoI_m1.0"],
                s["RISC_Add_FixedK4"],
            )
            lines.append(
                f"| {ds_name} | {ak} | {p0['mean_coverage']*100:.1f}% ({p0['mean_emp_risk']*100:.1f}% / {p0['avg_tok']:,.0f}) "
                f"| {cv05['mean_coverage']*100:.1f}% ({cv05['mean_emp_risk']*100:.1f}% / {cv05['risk_control_rate']*100:.0f}% / {cv05['avg_tok']:,.0f}) "
                f"| {c10['mean_coverage']*100:.1f}% ({c10['mean_emp_risk']*100:.1f}% / {c10['risk_control_rate']*100:.0f}% / {c10['avg_tok']:,.0f}) "
                f"| **{cv10['mean_coverage']*100:.1f}%** ({cv10['mean_emp_risk']*100:.1f}% / {cv10['risk_control_rate']*100:.0f}% / {cv10['avg_tok']:,.0f}) "
                f"| {ra4['mean_coverage']*100:.1f}% ({ra4['mean_emp_risk']*100:.1f}% / {ra4['avg_tok']:,.0f}) |"
            )

    lines.extend(
        [
            "",
            "### 2C. 实证匹配风险最大覆盖率（`PACT_DisagreeGate_Shrink_m0.5` vs `RISC_Add_FixedK4` & `RISC_TPCS_FixedK4`, `α=0.05 / 0.08 / 0.10`）",
            "",
            "| Dataset | α | `DisagreeShrink05` MaxCov (Tok) | `RISC_Add_K4` MaxCov (Tok) | ΔCov vs RISC_Add_K4 (p) / ΔTok | ΔCov vs RISC_TPCS_K4 (p) |",
            "| :--- | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    emp = report["probe1a_ltt"]["matched_empirical_risk_coverage"]
    for ds_name in ALL_7_DATASETS:
        for ak in ("0.05", "0.08", "0.10"):
            blk = emp[ds_name]["by_alpha"][ak]
            s = blk["strategies"]
            ds05, ra4 = s["PACT_DisagreeGate_Shrink_m0.5"], s["RISC_Add_FixedK4"]
            d_add = blk["paired"]["PACT_DisagreeShrink05_vs_RISC_Add_K4"]
            d_tpcs = blk["paired"]["PACT_DisagreeShrink05_vs_RISC_TPCS_K4"]
            lines.append(
                f"| {ds_name} | {ak} | {ds05['max_coverage_at_risk']*100:.1f}% ({ds05['avg_tok']:,.0f}) "
                f"| {ra4['max_coverage_at_risk']*100:.1f}% ({ra4['avg_tok']:,.0f}) "
                f"| {d_add['delta_coverage']['diff_B_minus_A']*100:+.1f}pp ({d_add['delta_coverage']['p_value_display']}) / {d_add['delta_tokens']['diff_B_minus_A']:+,.0f} "
                f"| {d_tpcs['delta_coverage']['diff_B_minus_A']*100:+.1f}pp ({d_tpcs['delta_coverage']['p_value_display']}) |"
            )

    lines.extend(
        [
            "",
            "### 2D. Hard-201 拟合的 VoI 岭回归系数与 Per-K Platt 参数快照",
            "",
            f"- VoI Ridge (Full Hard-201, `n_rows={report['hard201_models_summary']['voi_full']['n_rows']}`): "
            f"`b={report['hard201_models_summary']['voi_full']['b']:+.4f}`, "
            + ", ".join(f"`{fn}={w:+.4f}`" for fn, w in zip(VOI_FEAT_NAMES, report["hard201_models_summary"]["voi_full"]["w"])),
            f"- Per-K Platt (Full Hard-201): `K2={report['hard201_models_summary']['platt_full']['k2']}`, "
            f"`K4={report['hard201_models_summary']['platt_full']['k4']}`, "
            f"`K8={report['hard201_models_summary']['platt_full']['k8']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 lightweight mechanism probes (Probe 1A + 1B).")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[stage1-probes] Loading 7 benchmark datasets...", flush=True)
    datasets = _load_all_redteam_datasets()

    print("[stage1-probes] Building shared prefix caches...", flush=True)
    caches = {ds_name: _build_prefix_cache(datasets[ds_name], n_perms=args.n_perms, seed=args.seed) for ds_name in ALL_7_DATASETS}
    print(f"[stage1-probes] Prefix caches ready ({time.time() - t0:.1f}s)", flush=True)

    ba_pids = set(datasets["BeyondAIME-100"]["pids"])
    h201_models = _fit_hard201_models(caches["Hard-201"], ba_pids)
    voi_preds: dict[str, np.ndarray] = {}
    platt_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ds_name in ALL_7_DATASETS:
        vp, p2, p4, p8 = _apply_hard201_models_to_cache(ds_name, caches[ds_name], h201_models)
        voi_preds[ds_name] = vp
        platt_scores[ds_name] = (p2, p4, p8)

    print("[stage1-probes] Running Probe 1B (K4->K8 VoI Brake + 5-seed control)...", flush=True)
    probe1b_res = _run_probe1b(caches, voi_preds, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[stage1-probes] Probe 1B done ({time.time() - t0:.1f}s)", flush=True)

    print("[stage1-probes] Running Probe 1A & Certified-VoI-PACT vs RISC...", flush=True)
    probe1a_res = _run_probe1a_ltt(caches, platt_scores, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[stage1-probes] Probe 1A done ({time.time() - t0:.1f}s)", flush=True)

    report: dict[str, Any] = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "hard201_models_summary": {
            "voi_full": h201_models["voi_full"],
            "voi_noba": h201_models["voi_noba"],
            "platt_full": {
                "k2": serialize_calibrator(h201_models["platt_full"][0]),
                "k4": serialize_calibrator(h201_models["platt_full"][1]),
                "k8": serialize_calibrator(h201_models["platt_full"][2]),
            },
        },
        "probe1b_voi": probe1b_res,
        "probe1a_ltt": probe1a_res,
    }
    report["stage1_gates"] = _evaluate_stage1_gates(report)
    report["elapsed_s"] = round(time.time() - t0, 2)

    (OUT_DIR / "pact_stage1_probes_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "PACT_STAGE1_PROBES_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[stage1-probes] COMPLETE in {report['elapsed_s']}s -> {OUT_DIR / 'PACT_STAGE1_PROBES_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
