"""WP-18 / WP-19 shared causal prefix mechanism engine, feature extraction, and statistical inference.

Strictly offline and deterministic (0 API / 0 GPU). Preserves causal isolation:
prefix region classification and feature extraction never access ``correct``,
``reference_answer``, or suffix traces beyond ``k``.
"""

from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, norm

from ricl_experiment.pact import ensure_canonical_answers
from ricl_experiment.pact.math_equivalence import online_prefix_cluster_answers
from scripts.wp17_common import RESULTS_ROOT

PRUNE_EPS: float = 1e-11
WP18_OUT_ROOT = RESULTS_ROOT / "pact_wp18"
DEFAULT_DIAG_TAU: float = 0.40
HIST_REF_TAU: float = 0.6368
DEPLOY_REF_TAU: float = 0.55
DEFAULT_K: int = 4
DEFAULT_H: int = 8
DEFAULT_M: float = 1.0

CAUSAL_NUMERIC_FEATURE_KEYS: tuple[str, ...] = (
    "w1",
    "w2",
    "w_gap",
    "sum_w",
    "n_valid",
    "n_trunc_or_fail",
    "n_distinct_cands",
    "leader_count",
    "leader_share_valid",
    "dist_to_cutoff",
    "dist_to_k_gate",
    "prm_mean_valid",
    "prm_std_valid",
    "prm_min_valid",
    "prm_max_valid",
    "cross_family_agree_k2",
    "cross_family_leader_both",
    "prefix_tok",
    "prefix_log_tok",
)


def clip01(val: Any) -> float:
    """Clip a verifier score into [0, 1], mapping None or non-finite values to 0.0."""
    if val is None:
        return 0.0
    fv = float(val)
    if not math.isfinite(fv):
        return 0.0
    return max(0.0, min(1.0, fv))


def fixed40_taus(horizon: int = DEFAULT_H, m: float = DEFAULT_M) -> list[float]:
    """Return the Issue #84 §19.1 Fixed40 threshold grid."""
    scale = float(horizon) / (float(horizon) + float(m))
    return [round((0.05 + 0.945 * j / 39.0) * scale, 6) for j in range(40)]


def classify_prefix_region(
    masses: dict[str, float],
    *,
    k: int = DEFAULT_K,
    horizon: int = DEFAULT_H,
    tau: float = DEFAULT_DIAG_TAU,
    m: float = DEFAULT_M,
    eps: float = PRUNE_EPS,
) -> dict[str, Any]:
    """Partition an observed prefix mass dict into mutually exclusive continuation regions.

    Preserves insertion-order tie-breaking for ``leader`` and ``runner_up``, matching
    ``wp16_evaluators.prefix_decisions_safe``.
    """
    remaining = float(horizon - k)
    cutoff = (float(horizon) + float(m)) * float(tau)
    k_gate = (float(k) + float(m)) * float(tau)

    if not masses:
        return {
            "region": "no_valid_candidate",
            "leader": None,
            "runner_up": None,
            "w1": 0.0,
            "w2": 0.0,
            "runner_up_earlier": False,
            "prefix_exact_tie": False,
            "prefix_committed": False,
            "in_J": False,
            "in_J_strict": False,
            "remaining": remaining,
            "cutoff": cutoff,
            "k_gate": k_gate,
        }

    ordered_items = [(key, float(w)) for key, w in masses.items()]
    leader_idx = max(range(len(ordered_items)), key=lambda idx: ordered_items[idx][1])
    leader, w1 = ordered_items[leader_idx]

    other_indices = [idx for idx in range(len(ordered_items)) if idx != leader_idx]
    if other_indices:
        runner_idx = max(other_indices, key=lambda idx: ordered_items[idx][1])
        runner_up, w2 = ordered_items[runner_idx]
        runner_up_earlier = runner_idx < leader_idx
    else:
        runner_up, w2, runner_up_earlier = None, 0.0, False

    prefix_exact_tie = runner_up is not None and abs(w1 - w2) <= eps
    prefix_committed = (w1 / (float(k) + float(m))) >= float(tau)

    if prefix_committed:
        region = "prefix_committed"
    elif w1 + remaining < cutoff - eps:
        region = "unreachable"
    elif w2 + remaining < cutoff - eps:
        region = "leader_only"
    else:
        region = "open_competition"

    can_reach_cutoff_2 = (w2 + remaining) >= (cutoff - eps)
    can_overtake_strict = (w2 + remaining) > (w1 + eps)
    can_overtake_tie = can_overtake_strict or (runner_up_earlier and abs((w2 + remaining) - w1) <= eps)

    in_j_strict = (not prefix_committed) and can_reach_cutoff_2 and can_overtake_strict
    in_j = (not prefix_committed) and can_reach_cutoff_2 and can_overtake_tie

    return {
        "region": region,
        "leader": leader,
        "runner_up": runner_up,
        "w1": float(w1),
        "w2": float(w2),
        "runner_up_earlier": bool(runner_up_earlier),
        "prefix_exact_tie": bool(prefix_exact_tie),
        "prefix_committed": bool(prefix_committed),
        "in_J": bool(in_j),
        "in_J_strict": bool(in_j_strict),
        "remaining": remaining,
        "cutoff": cutoff,
        "k_gate": k_gate,
    }


def _trace_family_tag(trace: dict[str, Any], slot_idx: int) -> str:
    val = trace.get("side") or trace.get("model") or trace.get("cohort")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return f"slot{slot_idx % 2}"


def _build_prefix_masses(
    sub_traces: list[dict[str, Any]],
    sub_scores: list[float],
    canons: list[str | None],
) -> tuple[dict[str, float], list[bool], list[float], dict[str, int]]:
    masses: dict[str, float] = {}
    valid_flags: list[bool] = []
    valid_scores: list[float] = []
    cand_counts: dict[str, int] = collections.Counter()

    for tr, can, raw_w in zip(sub_traces, canons, sub_scores, strict=True):
        is_ok = (not tr.get("is_length_truncated")) and (not tr.get("skip_prm")) and (can is not None)
        valid_flags.append(is_ok)
        if is_ok and can is not None:
            w = clip01(raw_w)
            masses[can] = masses.get(can, 0.0) + w
            cand_counts[can] += 1
            valid_scores.append(w)
    return masses, valid_flags, valid_scores, cand_counts


def cluster_trace_prefix(
    traces: list[dict[str, Any]],
    *,
    cluster_mode: str = "legacy",
    angle_mode: str = "strict",
) -> list[str | None]:
    """Cluster an observed trace prefix using either legacy CARE or strictly causal v2_online clustering."""
    if cluster_mode == "legacy":
        return ensure_canonical_answers(traces)
    if cluster_mode == "v2_online":
        raws: list[str | None] = []
        for t in traces:
            fr = str(t.get("finish_reason") or "").strip().lower()
            is_trunc = bool(t.get("is_length_truncated") or fr in ("length", "reasoning_capped"))
            ext = t.get("extracted_answer")
            raws.append(None if (is_trunc or ext is None or not str(ext).strip()) else str(ext))
        return online_prefix_cluster_answers(raws, angle_mode=angle_mode)
    raise ValueError(f"Unknown cluster_mode: {cluster_mode!r}")


def extract_prefix_features(
    prefix_traces: list[dict[str, Any]],
    prefix_scores: list[float],
    *,
    k: int = DEFAULT_K,
    horizon: int = DEFAULT_H,
    tau: float = DEFAULT_DIAG_TAU,
    m: float = DEFAULT_M,
    cluster_mode: str = "legacy",
) -> dict[str, Any]:
    """Extract strictly causal features using only ``prefix_traces[:k]`` and ``prefix_scores[:k]``.

    Any ``correct`` or ``reference_answer`` keys are stripped before processing.
    """
    if len(prefix_traces) < k or len(prefix_scores) < k:
        raise ValueError(f"Expected at least {k} prefix traces and scores")

    # Strip truth labels so downstream helpers can never inspect ground-truth fields.
    sanitized: list[dict[str, Any]] = []
    for tr in prefix_traces[:k]:
        clean_tr = {key: val for key, val in tr.items() if key not in ("correct", "reference_answer")}
        sanitized.append(clean_tr)

    canons = cluster_trace_prefix(sanitized, cluster_mode=cluster_mode)
    ws_k = [0.0 if (t.get("skip_prm") or t.get("is_length_truncated")) else clip01(w) for t, w in zip(sanitized, prefix_scores[:k], strict=True)]
    masses, valid_flags, valid_scores, cand_counts = _build_prefix_masses(sanitized, ws_k, canons)
    reg = classify_prefix_region(masses, k=k, horizon=horizon, tau=tau, m=m)

    n_valid = len(valid_scores)
    n_trunc_or_fail = k - n_valid
    leader = reg["leader"]
    leader_count = int(cand_counts.get(leader, 0)) if leader is not None else 0
    leader_share_valid = float(leader_count / n_valid) if n_valid > 0 else 0.0

    if valid_scores:
        arr_ws = np.asarray(valid_scores, dtype=np.float64)
        prm_mean = float(np.mean(arr_ws))
        prm_std = float(np.std(arr_ws, ddof=0))
        prm_min = float(np.min(arr_ws))
        prm_max = float(np.max(arr_ws))
    else:
        prm_mean = prm_std = prm_min = prm_max = 0.0

    agree_k2 = 1.0 if (k >= 2 and valid_flags[0] and valid_flags[1] and canons[0] == canons[1]) else 0.0
    if leader is not None:
        leader_fams = {
            _trace_family_tag(tr, idx)
            for idx, (tr, ok, can) in enumerate(zip(sanitized, valid_flags, canons, strict=True))
            if ok and can == leader
        }
        leader_both_fams = 1.0 if len(leader_fams) >= 2 else 0.0
    else:
        leader_both_fams = 0.0

    prefix_tok = sum(int(t.get("total_tokens", 0) or 0) for t in sanitized)
    prefix_log_tok = math.log1p(max(0, prefix_tok))

    return {
        "region": reg["region"],
        "leader": leader,
        "in_J": reg["in_J"],
        "in_J_strict": reg["in_J_strict"],
        "prefix_committed": reg["prefix_committed"],
        "prefix_exact_tie": reg["prefix_exact_tie"],
        "w1": float(reg["w1"]),
        "w2": float(reg["w2"]),
        "w_gap": float(reg["w1"] - reg["w2"]),
        "sum_w": float(sum(valid_scores)),
        "n_valid": float(n_valid),
        "n_trunc_or_fail": float(n_trunc_or_fail),
        "n_distinct_cands": float(len(masses)),
        "leader_count": float(leader_count),
        "leader_share_valid": leader_share_valid,
        "dist_to_cutoff": float(reg["cutoff"] - reg["w1"]),
        "dist_to_k_gate": float(reg["k_gate"] - reg["w1"]),
        "prm_mean_valid": prm_mean,
        "prm_std_valid": prm_std,
        "prm_min_valid": prm_min,
        "prm_max_valid": prm_max,
        "cross_family_agree_k2": agree_k2,
        "cross_family_leader_both": leader_both_fams,
        "prefix_tok": float(prefix_tok),
        "prefix_log_tok": float(prefix_log_tok),
    }


def _collect_masses_and_correct_audited(
    seq: list[dict[str, Any]],
    ws: list[float],
    canons: list[str | None],
) -> tuple[dict[str, float], dict[str, bool], list[str]]:
    """Aggregate cluster weights and correctness while auditing intra-cluster label contradictions."""
    masses: dict[str, float] = {}
    cand_corr: dict[str, bool] = {}
    seen_corr: dict[str, set[bool]] = collections.defaultdict(set)
    for tr, w, can in zip(seq, ws, canons, strict=True):
        fr = str(tr.get("finish_reason") or "").strip().lower()
        is_trunc = bool(tr.get("is_length_truncated") or fr in ("length", "reasoning_capped"))
        if is_trunc or tr.get("skip_prm") or can is None:
            continue
        masses[can] = masses.get(can, 0.0) + clip01(w)
        c_val = bool(tr.get("correct"))
        cand_corr[can] = cand_corr.get(can, False) or c_val
        seen_corr[can].add(c_val)
    mixed = [can for can, vals in seen_corr.items() if len(vals) > 1]
    return masses, cand_corr, mixed


def _collect_masses_and_correct(
    seq: list[dict[str, Any]],
    ws: list[float],
    canons: list[str | None],
) -> tuple[dict[str, float], dict[str, bool]]:
    masses, cand_corr, _ = _collect_masses_and_correct_audited(seq, ws, canons)
    return masses, cand_corr


def evaluate_sfg_for_path(
    seq: list[dict[str, Any]],
    scores: list[float],
    *,
    k: int = DEFAULT_K,
    horizon: int = DEFAULT_H,
    tau: float = DEFAULT_DIAG_TAU,
    m: float = DEFAULT_M,
    cluster_mode: str = "legacy",
    angle_mode: str = "strict",
    assert_identities: bool = True,
) -> dict[str, Any]:
    """Evaluate S (stop at k), F (freeze leader_k), and G (continue to horizon) on one sample path."""
    if len(seq) < horizon or len(scores) < horizon:
        raise ValueError(f"Path shorter than horizon {horizon}")

    seq_h = seq[:horizon]
    ws_h = [
        0.0
        if (
            t.get("skip_prm")
            or t.get("is_length_truncated")
            or str(t.get("finish_reason") or "").strip().lower() in ("length", "reasoning_capped")
        )
        else clip01(w)
        for t, w in zip(seq_h, scores[:horizon], strict=True)
    ]
    canons_k = cluster_trace_prefix(seq_h[:k], cluster_mode=cluster_mode, angle_mode=angle_mode)
    canons_h = cluster_trace_prefix(seq_h, cluster_mode=cluster_mode, angle_mode=angle_mode)
    lemma1_ok = canons_h[:k] == canons_k
    if assert_identities and not lemma1_ok:
        raise AssertionError(f"Lemma 1 prefix invariance violated: {canons_k!r} != {canons_h[:k]!r}")

    masses_k, corr_k = _collect_masses_and_correct(seq_h[:k], ws_h[:k], canons_k)
    masses_h, corr_h = _collect_masses_and_correct(seq_h, ws_h, canons_h)
    reg = classify_prefix_region(masses_k, k=k, horizon=horizon, tau=tau, m=m)
    leader_k = reg["leader"]
    w1_k = float(reg["w1"])

    # Action S: commit or abstain at k
    acc_s = bool(leader_k is not None and (w1_k / (float(k) + float(m))) >= float(tau))
    ans_s = leader_k if acc_s else None
    y_s = int(corr_k[leader_k]) if (acc_s and leader_k is not None) else 0
    w_s = int(not bool(corr_k[leader_k])) if (acc_s and leader_k is not None) else 0

    # Action F: freeze leader_k, accumulate its support through horizon
    w_f = float(masses_h.get(leader_k, 0.0)) if leader_k is not None else 0.0
    acc_f = bool(leader_k is not None and (w_f / (float(horizon) + float(m))) >= float(tau))
    ans_f = leader_k if acc_f else None
    corr_f_val = bool(corr_h.get(leader_k, corr_k.get(leader_k, False))) if leader_k is not None else False
    y_f = int(corr_f_val) if acc_f else 0
    w_f_err = int(not corr_f_val) if acc_f else 0

    # Action G: open competition across all candidates up to horizon
    leader_h = max(masses_h, key=lambda c: masses_h[c]) if masses_h else None
    w1_h = float(masses_h[leader_h]) if leader_h is not None else 0.0
    acc_g = bool(leader_h is not None and (w1_h / (float(horizon) + float(m))) >= float(tau))
    ans_g = leader_h if acc_g else None
    corr_g_val = bool(corr_h[leader_h]) if leader_h is not None else False
    y_g = int(corr_g_val) if acc_g else 0
    w_g = int(not corr_g_val) if acc_g else 0

    identity_ok = ((y_g - y_s) == (y_f - y_s) + (y_g - y_f)) and ((w_g - w_s) == (w_f_err - w_s) + (w_g - w_f_err))
    unreachable_ok = reg["region"] != "unreachable" or (
        (not acc_f) and (not acc_g) and y_f == 0 and w_f_err == 0 and y_g == 0 and w_g == 0
    )
    leader_only_ok = reg["region"] != "leader_only" or (
        acc_f == acc_g and ans_f == ans_g and y_f == y_g and w_f_err == w_g
    )
    if assert_identities:
        if not identity_ok:
            raise AssertionError("SFG telescoping identity violated")
        if not unreachable_ok:
            raise AssertionError("Unreachable region produced non-abstain F/G outcome")
        if not leader_only_ok:
            raise AssertionError("Leader-only region F/G mismatch")

    orig_leader_correct = bool(leader_k is not None and corr_k.get(leader_k, False))
    retained_orig_answer = bool(acc_g and leader_k is not None and ans_g == leader_k)

    features = extract_prefix_features(seq_h[:k], scores[:k], k=k, horizon=horizon, tau=tau, m=m, cluster_mode=cluster_mode)
    tok_prefix = int(sum(int(t.get("total_tokens", 0) or 0) for t in seq_h[:k]))
    tok_suffix = int(sum(int(t.get("total_tokens", 0) or 0) for t in seq_h[k:horizon]))

    return {
        "region": reg["region"],
        "in_J": reg["in_J"],
        "in_J_strict": reg["in_J_strict"],
        "prefix_committed": reg["prefix_committed"],
        "prefix_exact_tie": reg["prefix_exact_tie"],
        "leader_k": leader_k,
        "runner_up_k": reg["runner_up"],
        "leader_h": leader_h,
        "w1_k": float(w1_k),
        "w2_k": float(reg["w2"]),
        "w_f": float(w_f),
        "w1_h": float(w1_h),
        "acc_s": acc_s,
        "y_s": y_s,
        "w_s": w_s,
        "ans_s": ans_s,
        "acc_f": acc_f,
        "y_f": y_f,
        "w_f_err": w_f_err,
        "ans_f": ans_f,
        "acc_g": acc_g,
        "y_g": y_g,
        "w_g": w_g,
        "ans_g": ans_g,
        "dy_g_s": y_g - y_s,
        "dy_f_s": y_f - y_s,
        "dy_g_f": y_g - y_f,
        "dw_g_s": w_g - w_s,
        "dw_f_s": w_f_err - w_s,
        "dw_g_f": w_g - w_f_err,
        "orig_leader_correct": orig_leader_correct,
        "retained_orig_answer": retained_orig_answer,
        "keep_orig_correct": int(y_g == 1 and orig_leader_correct and ans_g == leader_k),
        "newly_added_keep_orig_correct": int(y_s == 0 and y_g == 1 and orig_leader_correct and ans_g == leader_k),
        "wrong_to_correct": int(leader_k is not None and (not orig_leader_correct) and y_g == 1),
        "correct_to_wrong": int(orig_leader_correct and w_g == 1),
        "no_ans_to_correct": int(leader_k is None and y_g == 1),
        "correct_to_abstain": int(y_s == 1 and (not acc_g)),
        "abstain_to_wrong": int((not acc_s) and w_g == 1),
        "keep_orig_wrong": int(leader_k is not None and (not orig_leader_correct) and w_g == 1 and ans_g == leader_k),
        "wrong_to_other_wrong": int(leader_k is not None and (not orig_leader_correct) and w_g == 1 and ans_g != leader_k),
        "tok_prefix": tok_prefix,
        "tok_suffix": tok_suffix,
        "tok_total": tok_prefix + tok_suffix,
        "checks": {
            "lemma1_ok": lemma1_ok,
            "identity_ok": identity_ok,
            "unreachable_ok": unreachable_ok,
            "leader_only_ok": leader_only_ok,
        },
        "features": features,
    }


def summarize_sfg_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate SFG diagnostics, transition counts, and answer-retention Wilson CI."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    reg_counts = collections.Counter(r["region"] for r in records)
    n_j = sum(1 for r in records if r["in_J"])
    n_j_strict = sum(1 for r in records if r["in_J_strict"])

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        m_n = len(sub)
        if m_n == 0:
            return {"n": 0}
        ys = sum(r["y_s"] for r in sub)
        yf = sum(r["y_f"] for r in sub)
        yg = sum(r["y_g"] for r in sub)
        ws = sum(r["w_s"] for r in sub)
        wf = sum(r["w_f_err"] for r in sub)
        wg = sum(r["w_g"] for r in sub)
        accs = sum(int(r["acc_s"]) for r in sub)
        accf = sum(int(r["acc_f"]) for r in sub)
        accg = sum(int(r["acc_g"]) for r in sub)
        orig_corr = sum(int(r["orig_leader_correct"]) for r in sub)
        new_corr = sum(1 for r in sub if r["y_s"] == 0 and r["y_g"] == 1)
        new_corr_keep = sum(r["newly_added_keep_orig_correct"] for r in sub)
        lo_keep, hi_keep = wilson_ci(new_corr_keep, new_corr, alpha=0.05) if new_corr > 0 else (0.0, 1.0)
        return {
            "n": m_n,
            "s_acc_n": accs,
            "s_y_n": ys,
            "s_w_n": ws,
            "f_acc_n": accf,
            "f_y_n": yf,
            "f_w_n": wf,
            "g_acc_n": accg,
            "g_y_n": yg,
            "g_w_n": wg,
            "s_c100": round(100.0 * ys / m_n, 2),
            "f_c100": round(100.0 * yf / m_n, 2),
            "g_c100": round(100.0 * yg / m_n, 2),
            "dy_g_s_pp": round(100.0 * (yg - ys) / m_n, 2),
            "dy_f_s_pp": round(100.0 * (yf - ys) / m_n, 2),
            "dy_g_f_pp": round(100.0 * (yg - yf) / m_n, 2),
            "dw_g_s_pp": round(100.0 * (wg - ws) / m_n, 2),
            "dw_f_s_pp": round(100.0 * (wf - ws) / m_n, 2),
            "dw_g_f_pp": round(100.0 * (wg - wf) / m_n, 2),
            "orig_leader_correct_pct": round(100.0 * orig_corr / m_n, 2),
            "newly_added_correct_n": new_corr,
            "newly_added_keep_orig_n": new_corr_keep,
            "newly_added_keep_orig_pct": round(100.0 * new_corr_keep / new_corr, 2) if new_corr > 0 else None,
            "newly_added_keep_orig_wilson95_pct": [round(100.0 * lo_keep, 2), round(100.0 * hi_keep, 2)] if new_corr > 0 else None,
            "transitions": {
                "keep_orig_correct": sum(r["keep_orig_correct"] for r in sub),
                "newly_added_keep_orig_correct": new_corr_keep,
                "wrong_to_correct": sum(r["wrong_to_correct"] for r in sub),
                "correct_to_wrong": sum(r["correct_to_wrong"] for r in sub),
                "no_ans_to_correct": sum(r["no_ans_to_correct"] for r in sub),
                "correct_to_abstain": sum(r["correct_to_abstain"] for r in sub),
                "abstain_to_wrong": sum(r["abstain_to_wrong"] for r in sub),
                "keep_orig_wrong": sum(r["keep_orig_wrong"] for r in sub),
                "wrong_to_other_wrong": sum(r["wrong_to_other_wrong"] for r in sub),
            },
        }

    return {
        "n": n,
        "regions": {
            key: {"count": int(reg_counts.get(key, 0)), "pct": round(100.0 * reg_counts.get(key, 0) / n, 2)}
            for key in ("no_valid_candidate", "prefix_committed", "unreachable", "leader_only", "open_competition")
        },
        "in_J_n": n_j,
        "in_J_pct": round(100.0 * n_j / n, 2),
        "in_J_strict_n": n_j_strict,
        "in_J_strict_pct": round(100.0 * n_j_strict / n, 2),
        "all": _agg(records),
        "J": _agg([r for r in records if r["in_J"]]),
        "J_strict": _agg([r for r in records if r["in_J_strict"]]),
    }


def evaluate_sfpg_for_path(
    seq: list[dict[str, Any]],
    scores: list[float],
    *,
    k: int = DEFAULT_K,
    horizon: int = DEFAULT_H,
    tau: float = DEFAULT_DIAG_TAU,
    m: float = DEFAULT_M,
    cluster_mode: str = "v2_online",
    angle_mode: str = "strict",
    assert_identities: bool = True,
) -> dict[str, Any]:
    """Evaluate S (prefix stop), F (freeze leader_k), P (freeze prefix candidate set), and G (open competition).

    F, P, and G share identical suffix traces, clustering, verifier weights, denominator (horizon + m),
    and threshold tau without renormalization. Also verifies Direction A's unreachable boundary
    ``(horizon + m) * tau > (horizon - k) => P === G`` with zero counterexamples.
    """
    if len(seq) < horizon or len(scores) < horizon:
        raise ValueError(f"Path shorter than horizon {horizon}")

    seq_h = seq[:horizon]
    ws_h = [
        0.0
        if (
            t.get("skip_prm")
            or t.get("is_length_truncated")
            or str(t.get("finish_reason") or "").strip().lower() in ("length", "reasoning_capped")
        )
        else clip01(w)
        for t, w in zip(seq_h, scores[:horizon], strict=True)
    ]
    canons_k = cluster_trace_prefix(seq_h[:k], cluster_mode=cluster_mode, angle_mode=angle_mode)
    canons_h = cluster_trace_prefix(seq_h, cluster_mode=cluster_mode, angle_mode=angle_mode)
    lemma1_ok = canons_h[:k] == canons_k
    if assert_identities and not lemma1_ok:
        raise AssertionError(f"Lemma 1 prefix invariance violated: {canons_k!r} != {canons_h[:k]!r}")

    masses_k, corr_k, mixed_k = _collect_masses_and_correct_audited(seq_h[:k], ws_h[:k], canons_k)
    masses_h, corr_h, mixed_h = _collect_masses_and_correct_audited(seq_h, ws_h, canons_h)
    reg = classify_prefix_region(masses_k, k=k, horizon=horizon, tau=tau, m=m)
    leader_k = reg["leader"]
    w1_k = float(reg["w1"])
    denom_h = float(horizon) + float(m)

    # Action S: stop at k
    acc_s = bool(leader_k is not None and (w1_k / (float(k) + float(m))) >= float(tau))
    ans_s = leader_k if acc_s else None
    y_s = int(corr_k[leader_k]) if (acc_s and leader_k is not None) else 0
    w_s = int(not bool(corr_k[leader_k])) if (acc_s and leader_k is not None) else 0

    # Action F: freeze leader_k only
    w_f = float(masses_h.get(leader_k, 0.0)) if leader_k is not None else 0.0
    acc_f = bool(leader_k is not None and (w_f / denom_h) >= float(tau))
    ans_f = leader_k if acc_f else None
    corr_f_val = bool(corr_h.get(leader_k, corr_k.get(leader_k, False))) if leader_k is not None else False
    y_f = int(corr_f_val) if acc_f else 0
    w_f_err = int(not corr_f_val) if acc_f else 0

    # Action P: restrict competition to candidates already observed in prefix[:k] (no renormalization)
    masses_p = {cand: float(masses_h.get(cand, 0.0)) for cand in masses_k}
    leader_p = max(masses_p, key=lambda c: masses_p[c]) if masses_p else None
    w1_p = float(masses_p[leader_p]) if leader_p is not None else 0.0
    acc_p = bool(leader_p is not None and (w1_p / denom_h) >= float(tau))
    ans_p = leader_p if acc_p else None
    corr_p_val = bool(corr_h.get(leader_p, corr_k.get(leader_p, False))) if leader_p is not None else False
    y_p = int(corr_p_val) if acc_p else 0
    w_p_err = int(not corr_p_val) if acc_p else 0

    # Action G: open competition across all candidates up to horizon
    leader_h = max(masses_h, key=lambda c: masses_h[c]) if masses_h else None
    w1_h = float(masses_h[leader_h]) if leader_h is not None else 0.0
    acc_g = bool(leader_h is not None and (w1_h / denom_h) >= float(tau))
    ans_g = leader_h if acc_g else None
    corr_g_val = bool(corr_h[leader_h]) if leader_h is not None else False
    y_g = int(corr_g_val) if acc_g else 0
    w_g = int(not corr_g_val) if acc_g else 0

    # Sequential-honest variants (if prefix already committed at S, keep S decision unchanged)
    seq_acc_f = acc_s if reg["prefix_committed"] else acc_f
    seq_y_f = y_s if reg["prefix_committed"] else y_f
    seq_w_f = w_s if reg["prefix_committed"] else w_f_err
    seq_acc_p = acc_s if reg["prefix_committed"] else acc_p
    seq_y_p = y_s if reg["prefix_committed"] else y_p
    seq_w_p = w_s if reg["prefix_committed"] else w_p_err
    seq_acc_g = acc_s if reg["prefix_committed"] else acc_g
    seq_y_g = y_s if reg["prefix_committed"] else y_g
    seq_w_g = w_s if reg["prefix_committed"] else w_g

    # Theoretical invariant checks
    sfpg_y_id_ok = (y_g - y_s) == (y_f - y_s) + (y_p - y_f) + (y_g - y_p)
    sfpg_w_id_ok = (w_g - w_s) == (w_f_err - w_s) + (w_p_err - w_f_err) + (w_g - w_p_err)
    seq_id_ok = ((seq_y_g - y_s) == (seq_y_f - y_s) + (seq_y_p - seq_y_f) + (seq_y_g - seq_y_p)) and (
        (seq_w_g - w_s) == (seq_w_f - w_s) + (seq_w_p - seq_w_f) + (seq_w_g - seq_w_p)
    )
    unreachable_ok = reg["region"] != "unreachable" or (
        (not acc_f)
        and (not acc_p)
        and (not acc_g)
        and y_f == 0
        and y_p == 0
        and y_g == 0
        and w_f_err == 0
        and w_p_err == 0
        and w_g == 0
    )
    leader_only_ok = reg["region"] != "leader_only" or (
        acc_f == acc_p == acc_g
        and ans_f == ans_p == ans_g
        and y_f == y_p == y_g
        and w_f_err == w_p_err == w_g
    )
    is_pg_unreachable_zone = (denom_h * float(tau)) > (float(horizon - k) + PRUNE_EPS)
    pg_unreachable_ok = (not is_pg_unreachable_zone) or (
        acc_p == acc_g and ans_p == ans_g and y_p == y_g and w_p_err == w_g
    )
    if assert_identities:
        if not (sfpg_y_id_ok and sfpg_w_id_ok and seq_id_ok):
            raise AssertionError("SFPG telescoping identity violated")
        if not unreachable_ok:
            raise AssertionError("Unreachable region produced non-abstain F/P/G outcome")
        if not leader_only_ok:
            raise AssertionError("Leader-only region F/P/G mismatch")
        if not pg_unreachable_ok:
            raise AssertionError(
                f"Direction A zero-effect boundary (H+m)*tau={denom_h * tau:.4f} > H-k={horizon - k} violated: "
                f"P=({acc_p},{ans_p}) vs G=({acc_g},{ans_g})"
            )

    # Generation -> Ranking -> Acceptance 3-stage funnel
    prefix_has_correct = any(bool(corr_k.get(c, False)) for c in masses_k)
    prefix_has_nonleader_correct = any(c != leader_k and bool(corr_k.get(c, False)) for c in masses_k)
    suffix_new_correct_cands = {
        can
        for tr, can in zip(seq_h[k:horizon], canons_h[k:horizon], strict=True)
        if (
            not tr.get("skip_prm")
            and not tr.get("is_length_truncated")
            and str(tr.get("finish_reason") or "").strip().lower() not in ("length", "reasoning_capped")
            and can is not None
            and (can not in masses_k)
            and bool(tr.get("correct"))
        )
    }
    suffix_has_new_correct = int(bool(suffix_new_correct_cands))
    new_correct_wins_raw_agg = int(leader_h is not None and (leader_h not in masses_k) and bool(corr_h.get(leader_h, False)))
    new_correct_clears_gate = int(acc_g and ans_g is not None and (ans_g not in masses_k) and y_g == 1)

    prefix_nonleader_wins_raw_p = int(leader_p is not None and leader_p != leader_k and bool(corr_h.get(leader_p, False)))
    prefix_nonleader_clears_gate_p = int(acc_p and ans_p is not None and ans_p != leader_k and y_p == 1)

    orig_leader_correct = bool(leader_k is not None and corr_k.get(leader_k, False))
    tok_prefix = int(sum(int(t.get("total_tokens", 0) or 0) for t in seq_h[:k]))
    tok_suffix = int(sum(int(t.get("total_tokens", 0) or 0) for t in seq_h[k:horizon]))

    return {
        "region": reg["region"],
        "in_J": reg["in_J"],
        "in_J_strict": reg["in_J_strict"],
        "prefix_committed": reg["prefix_committed"],
        "prefix_exact_tie": reg["prefix_exact_tie"],
        "is_pg_unreachable_zone": is_pg_unreachable_zone,
        "leader_k": leader_k,
        "runner_up_k": reg["runner_up"],
        "leader_p": leader_p,
        "leader_h": leader_h,
        "w1_k": float(w1_k),
        "w2_k": float(reg["w2"]),
        "w_f": float(w_f),
        "w1_p": float(w1_p),
        "w1_h": float(w1_h),
        "acc_s": acc_s,
        "y_s": y_s,
        "w_s": w_s,
        "ans_s": ans_s,
        "acc_f": acc_f,
        "y_f": y_f,
        "w_f_err": w_f_err,
        "ans_f": ans_f,
        "acc_p": acc_p,
        "y_p": y_p,
        "w_p_err": w_p_err,
        "ans_p": ans_p,
        "acc_g": acc_g,
        "y_g": y_g,
        "w_g": w_g,
        "ans_g": ans_g,
        "seq_acc_f": seq_acc_f,
        "seq_y_f": seq_y_f,
        "seq_w_f": seq_w_f,
        "seq_acc_p": seq_acc_p,
        "seq_y_p": seq_y_p,
        "seq_w_p": seq_w_p,
        "seq_acc_g": seq_acc_g,
        "seq_y_g": seq_y_g,
        "seq_w_g": seq_w_g,
        "raw_y_s": int(corr_k[leader_k]) if leader_k is not None else 0,
        "raw_y_f": int(corr_h.get(leader_k, False)) if leader_k is not None else 0,
        "raw_y_p": int(corr_h.get(leader_p, False)) if leader_p is not None else 0,
        "raw_y_g": int(corr_h[leader_h]) if leader_h is not None else 0,
        "orig_leader_correct": orig_leader_correct,
        "prefix_has_correct": bool(prefix_has_correct),
        "prefix_has_nonleader_correct": bool(prefix_has_nonleader_correct),
        "suffix_has_new_correct": suffix_has_new_correct,
        "new_correct_wins_raw_agg": new_correct_wins_raw_agg,
        "new_correct_clears_gate": new_correct_clears_gate,
        "prefix_nonleader_wins_raw_p": prefix_nonleader_wins_raw_p,
        "prefix_nonleader_clears_gate_p": prefix_nonleader_clears_gate_p,
        "keep_orig_correct": int(y_g == 1 and orig_leader_correct and ans_g == leader_k),
        "newly_added_keep_orig_correct": int(y_s == 0 and y_g == 1 and orig_leader_correct and ans_g == leader_k),
        "true_err_to_corr_pf": int(leader_k is not None and (not orig_leader_correct) and y_p == 1 and ans_p != leader_k),
        "true_err_to_corr_gp": int(leader_k is not None and (not orig_leader_correct) and y_g == 1 and (ans_g not in masses_k)),
        "wrong_to_correct": int(leader_k is not None and (not orig_leader_correct) and y_g == 1),
        "correct_to_wrong": int(orig_leader_correct and w_g == 1),
        "no_ans_to_correct": int(leader_k is None and y_g == 1),
        "correct_to_abstain": int(y_s == 1 and (not acc_g)),
        "abstain_to_wrong": int((not acc_s) and w_g == 1),
        "keep_orig_wrong": int(leader_k is not None and (not orig_leader_correct) and w_g == 1 and ans_g == leader_k),
        "wrong_to_other_wrong": int(leader_k is not None and (not orig_leader_correct) and w_g == 1 and ans_g != leader_k),
        "mixed_corr_clusters_k": len(mixed_k),
        "mixed_corr_clusters_h": len(mixed_h),
        "tok_prefix": tok_prefix,
        "tok_suffix": tok_suffix,
        "tok_total": tok_prefix + tok_suffix,
        "checks": {
            "lemma1_ok": lemma1_ok,
            "sfpg_y_id_ok": sfpg_y_id_ok,
            "sfpg_w_id_ok": sfpg_w_id_ok,
            "seq_id_ok": seq_id_ok,
            "unreachable_ok": unreachable_ok,
            "leader_only_ok": leader_only_ok,
            "pg_unreachable_ok": pg_unreachable_ok,
        },
    }


def _paired_binary_delta_stats(a_vals: list[int], b_vals: list[int]) -> dict[str, Any]:
    """Compute paired difference A - B with positive/negative flips, net pp, and Tango 95% CI."""
    n = len(a_vals)
    if n == 0:
        return {"n": 0}
    n11 = sum(1 for a, b in zip(a_vals, b_vals, strict=True) if a == 1 and b == 1)
    n10 = sum(1 for a, b in zip(a_vals, b_vals, strict=True) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(a_vals, b_vals, strict=True) if a == 0 and b == 1)
    n00 = sum(1 for a, b in zip(a_vals, b_vals, strict=True) if a == 0 and b == 0)
    tango = paired_binary_score_ci(n11, n10, n01, n00, alpha=0.05)
    return {
        "n": n,
        "n_pos": n10,
        "n_neg": n01,
        "net_n": n10 - n01,
        "net_pp": round(tango["diff_c100"], 2),
        "ci95_pp": [round(tango["ci_lo_c100"], 2), round(tango["ci_hi_c100"], 2)],
    }


def summarize_sfpg_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate S/F/P/G increments, Tango CIs, funnel metrics, and answer-retention ratios."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    reg_counts = collections.Counter(r["region"] for r in records)

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        m_n = len(sub)
        if m_n == 0:
            return {"n": 0}
        arms: dict[str, dict[str, Any]] = {}
        for arm, ak, yk, wk in (
            ("S", "acc_s", "y_s", "w_s"),
            ("F", "acc_f", "y_f", "w_f_err"),
            ("P", "acc_p", "y_p", "w_p_err"),
            ("G", "acc_g", "y_g", "w_g"),
            ("SeqF", "seq_acc_f", "seq_y_f", "seq_w_f"),
            ("SeqP", "seq_acc_p", "seq_y_p", "seq_w_p"),
            ("SeqG", "seq_acc_g", "seq_y_g", "seq_w_g"),
        ):
            acc_n = sum(int(bool(r[ak])) for r in sub)
            y_n = sum(int(r[yk]) for r in sub)
            w_n = sum(int(r[wk]) for r in sub)
            arms[arm] = {
                "acc_n": acc_n,
                "y_n": y_n,
                "w_n": w_n,
                "abstain_n": m_n - acc_n,
                "c100": round(100.0 * y_n / m_n, 2),
                "risk_pct": round(100.0 * w_n / acc_n, 2) if acc_n > 0 else None,
            }

        ys = [int(r["y_s"]) for r in sub]
        yf = [int(r["y_f"]) for r in sub]
        yp = [int(r["y_p"]) for r in sub]
        yg = [int(r["y_g"]) for r in sub]
        ws = [int(r["w_s"]) for r in sub]
        wf = [int(r["w_f_err"]) for r in sub]
        wp = [int(r["w_p_err"]) for r in sub]
        wg = [int(r["w_g"]) for r in sub]

        new_corr_items = [r for r in sub if r["y_s"] == 0 and r["y_g"] == 1]
        new_corr_n = len(new_corr_items)
        new_corr_keep = sum(int(r["newly_added_keep_orig_correct"]) for r in new_corr_items)
        lo_k, hi_k = wilson_ci(new_corr_keep, new_corr_n, alpha=0.05) if new_corr_n > 0 else (0.0, 1.0)

        suf_gen = sum(int(r["suffix_has_new_correct"]) for r in sub)
        suf_win = sum(int(r["new_correct_wins_raw_agg"]) for r in sub)
        suf_gate = sum(int(r["new_correct_clears_gate"]) for r in sub)

        return {
            "n": m_n,
            "arms": arms,
            "deltas_Y": {
                "F_minus_S": _paired_binary_delta_stats(yf, ys),
                "P_minus_F": _paired_binary_delta_stats(yp, yf),
                "G_minus_P": _paired_binary_delta_stats(yg, yp),
                "G_minus_S": _paired_binary_delta_stats(yg, ys),
            },
            "deltas_W": {
                "F_minus_S": _paired_binary_delta_stats(wf, ws),
                "P_minus_F": _paired_binary_delta_stats(wp, wf),
                "G_minus_P": _paired_binary_delta_stats(wg, wp),
                "G_minus_S": _paired_binary_delta_stats(wg, ws),
            },
            "raw_ungated": {
                "S_c100": round(100.0 * sum(r["raw_y_s"] for r in sub) / m_n, 2),
                "F_c100": round(100.0 * sum(r["raw_y_f"] for r in sub) / m_n, 2),
                "P_c100": round(100.0 * sum(r["raw_y_p"] for r in sub) / m_n, 2),
                "G_c100": round(100.0 * sum(r["raw_y_g"] for r in sub) / m_n, 2),
            },
            "orig_leader_correct_n": sum(int(r["orig_leader_correct"]) for r in sub),
            "orig_leader_correct_pct": round(100.0 * sum(int(r["orig_leader_correct"]) for r in sub) / m_n, 2),
            "newly_added_correct_n": new_corr_n,
            "newly_added_keep_orig_n": new_corr_keep,
            "newly_added_keep_orig_pct": round(100.0 * new_corr_keep / new_corr_n, 2) if new_corr_n > 0 else None,
            "newly_added_keep_orig_wilson95_pct": [round(100.0 * lo_k, 2), round(100.0 * hi_k, 2)] if new_corr_n > 0 else None,
            "funnel_new_answer": {
                "suffix_generated_new_correct_n": suf_gen,
                "suffix_generated_pct": round(100.0 * suf_gen / m_n, 2),
                "new_correct_wins_raw_agg_n": suf_win,
                "new_correct_wins_raw_agg_pct": round(100.0 * suf_win / m_n, 2),
                "new_correct_clears_gate_n": suf_gate,
                "new_correct_clears_gate_pct": round(100.0 * suf_gate / m_n, 2),
                "prefix_nonleader_wins_raw_p_n": sum(int(r["prefix_nonleader_wins_raw_p"]) for r in sub),
                "prefix_nonleader_clears_gate_p_n": sum(int(r["prefix_nonleader_clears_gate_p"]) for r in sub),
            },
            "transitions": {
                "keep_orig_correct": sum(r["keep_orig_correct"] for r in sub),
                "newly_added_keep_orig_correct": new_corr_keep,
                "true_err_to_corr_pf": sum(r["true_err_to_corr_pf"] for r in sub),
                "true_err_to_corr_gp": sum(r["true_err_to_corr_gp"] for r in sub),
                "wrong_to_correct": sum(r["wrong_to_correct"] for r in sub),
                "correct_to_wrong": sum(r["correct_to_wrong"] for r in sub),
                "no_ans_to_correct": sum(r["no_ans_to_correct"] for r in sub),
                "correct_to_abstain": sum(r["correct_to_abstain"] for r in sub),
                "abstain_to_wrong": sum(r["abstain_to_wrong"] for r in sub),
                "keep_orig_wrong": sum(r["keep_orig_wrong"] for r in sub),
                "wrong_to_other_wrong": sum(r["wrong_to_other_wrong"] for r in sub),
            },
            "mixed_corr_clusters_h_total": sum(r["mixed_corr_clusters_h"] for r in sub),
        }

    return {
        "n": n,
        "regions": {
            key: {"count": int(reg_counts.get(key, 0)), "pct": round(100.0 * reg_counts.get(key, 0) / n, 2)}
            for key in ("no_valid_candidate", "prefix_committed", "unreachable", "leader_only", "open_competition")
        },
        "in_J_n": sum(1 for r in records if r["in_J"]),
        "in_J_pct": round(100.0 * sum(1 for r in records if r["in_J"]) / n, 2),
        "in_J_strict_n": sum(1 for r in records if r["in_J_strict"]),
        "in_J_strict_pct": round(100.0 * sum(1 for r in records if r["in_J_strict"]) / n, 2),
        "all": _agg(records),
        "J": _agg([r for r in records if r["in_J"]]),
        "J_strict": _agg([r for r in records if r["in_J_strict"]]),
        "no_valid_candidate": _agg([r for r in records if r["region"] == "no_valid_candidate"]),
        "prefix_committed": _agg([r for r in records if r["prefix_committed"]]),
        "prefix_has_correct_0": _agg([r for r in records if not r["prefix_has_correct"]]),
        "prefix_has_correct_1": _agg([r for r in records if r["prefix_has_correct"]]),
        "J_prefix_has_correct_0": _agg([r for r in records if r["in_J"] and (not r["prefix_has_correct"])]),
        "J_prefix_has_correct_1": _agg([r for r in records if r["in_J"] and r["prefix_has_correct"]]),
    }


def wilson_ci(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Return two-sided (1 - alpha) Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return 0.0, 1.0
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial count k={k}, n={n}")
    z = float(norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    phat = k / n
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) / n) + z2 / (4.0 * n * n))
    if k == 0:
        return 0.0, min(1.0, center + half)
    if k == n:
        return max(0.0, center - half), 1.0
    return max(0.0, center - half), min(1.0, center + half)


def _tango_score_z(n: int, n10: int, n01: int, delta: float) -> float:
    """Evaluate Tango (1998) asymptotic score statistic Z(delta) for paired difference p1 - p2 = delta."""
    a_coef = 2.0 * n
    b_coef = (2.0 * n - n10 + n01) * delta - (n10 + n01)
    c_coef = -float(n01) * delta * (1.0 - delta)
    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    q21 = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
    q21 = min(max(q21, max(0.0, -delta)), 0.5 * (1.0 - delta))
    var_item = max(1e-18, 2.0 * q21 + delta * (1.0 - delta))
    return (float(n10 - n01) - float(n) * delta) / math.sqrt(float(n) * var_item)


def paired_binary_score_ci(
    n11: int,
    n10: int,
    n01: int,
    n00: int,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute Tango (1998) score confidence interval for paired proportion difference ``(n10 - n01) / N``."""
    n = int(n11) + int(n10) + int(n01) + int(n00)
    if n <= 0 or min(n11, n10, n01, n00) < 0:
        raise ValueError(f"Invalid 2x2 paired counts: {(n11, n10, n01, n00)}")
    z = float(norm.ppf(1.0 - alpha / 2.0))
    diff = (float(n10) - float(n01)) / float(n)

    if n10 == 0 and n01 == 0:
        z2 = z * z
        half = z2 / (float(n) + z2)
        lo, hi = -half, half
    else:
        eps = 1e-11
        lo_bound = -1.0 + eps
        hi_bound = 1.0 - eps
        if _tango_score_z(n, n10, n01, lo_bound) <= z:
            lo = -1.0
        else:
            r_pt = min(max(diff, lo_bound + eps), hi_bound - eps)
            if n10 == 0 and n01 == n:
                lo = -1.0
            else:
                # Find bracket strictly below z if diff == +1
                if _tango_score_z(n, n10, n01, r_pt) > z:
                    r_pt = hi_bound
                lo = float(brentq(lambda d: _tango_score_z(n, n10, n01, d) - z, lo_bound, r_pt, xtol=1e-10))

        if _tango_score_z(n, n10, n01, hi_bound) >= -z:
            hi = 1.0
        else:
            l_pt = max(min(diff, hi_bound - eps), lo_bound + eps)
            if n10 == n and n01 == 0:
                hi = 1.0
            else:
                if _tango_score_z(n, n10, n01, l_pt) < -z:
                    l_pt = lo_bound
                hi = float(brentq(lambda d: _tango_score_z(n, n10, n01, d) + z, l_pt, hi_bound, xtol=1e-10))

    lo = max(-1.0, min(diff, lo))
    hi = min(1.0, max(diff, hi))
    return {
        "n": n,
        "n11": int(n11),
        "n10": int(n10),
        "n01": int(n01),
        "n00": int(n00),
        "diff": diff,
        "diff_c100": 100.0 * diff,
        "ci_lo": lo,
        "ci_hi": hi,
        "ci_lo_c100": 100.0 * lo,
        "ci_hi_c100": 100.0 * hi,
        "discordant_rate": float(n10 + n01) / float(n),
    }


def _aggregate_by_gid(gids: list[str], values: np.ndarray) -> np.ndarray:
    """Aggregate item-level numeric vector into equal-weight per-question_group_id means."""
    buckets: dict[str, list[float]] = collections.defaultdict(list)
    for gid, val in zip(gids, values.tolist(), strict=True):
        buckets[str(gid)].append(float(val))
    return np.asarray([sum(buckets[g]) / len(buckets[g]) for g in sorted(buckets)], dtype=np.float64)


def stratified_paired_interaction_bootstrap(
    gids_h: list[str],
    diff_h: np.ndarray | list[float],
    gids_l: list[str],
    diff_l: np.ndarray | list[float],
    *,
    n_boot: int = 10_000,
    ci_level: float = 0.90,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Stratified group-cluster bootstrap for interaction I = 100 * (mean(diff_H) - mean(diff_L))."""
    arr_h = _aggregate_by_gid(gids_h, np.asarray(diff_h, dtype=np.float64)) if gids_h else np.asarray([], dtype=np.float64)
    arr_l = _aggregate_by_gid(gids_l, np.asarray(diff_l, dtype=np.float64)) if gids_l else np.asarray([], dtype=np.float64)
    if len(arr_h) == 0 or len(arr_l) == 0:
        return {
            "status": "insufficient_group",
            "I_pp": None,
            "mean_h_pp": None,
            "mean_l_pp": None,
            "ci_lo_pp": None,
            "ci_hi_pp": None,
            "n_h_gids": len(arr_h),
            "n_l_gids": len(arr_l),
            "ci_level": float(ci_level),
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    mean_h = float(np.mean(arr_h)) * 100.0
    mean_l = float(np.mean(arr_l)) * 100.0
    obs_i = mean_h - mean_l

    rng = np.random.default_rng(seed)
    boot_i = np.empty(n_boot, dtype=np.float64)
    nh = len(arr_h)
    nl = len(arr_l)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        cnt = min(chunk, n_boot - start)
        idx_h = rng.integers(0, nh, size=(cnt, nh))
        idx_l = rng.integers(0, nl, size=(cnt, nl))
        boot_h = np.mean(arr_h[idx_h], axis=1)
        boot_l = np.mean(arr_l[idx_l], axis=1)
        boot_i[start : start + cnt] = (boot_h - boot_l) * 100.0

    alpha = 1.0 - float(ci_level)
    lo = float(np.quantile(boot_i, alpha / 2.0))
    hi = float(np.quantile(boot_i, 1.0 - alpha / 2.0))
    return {
        "status": "ok",
        "I_pp": obs_i,
        "mean_h_pp": mean_h,
        "mean_l_pp": mean_l,
        "ci_lo_pp": lo,
        "ci_hi_pp": hi,
        "n_h_gids": int(nh),
        "n_l_gids": int(nl),
        "ci_level": float(ci_level),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def paired_cost_ratio_bootstrap(
    gids: list[str],
    cost_r: np.ndarray | list[float],
    cost_k6: np.ndarray | list[float],
    *,
    n_boot: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Paired group-cluster bootstrap for total cost ratio rho = sum(cost_R) / sum(cost_K6)."""
    if not gids:
        return {
            "status": "empty",
            "rho": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_gids": 0,
            "zero_denom_boot_count": 0,
            "ci_level": float(ci_level),
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    b_r: dict[str, list[float]] = collections.defaultdict(list)
    b_k: dict[str, list[float]] = collections.defaultdict(list)
    for gid, cr, ck in zip(gids, np.asarray(cost_r, dtype=np.float64).tolist(), np.asarray(cost_k6, dtype=np.float64).tolist(), strict=True):
        key = str(gid)
        b_r[key].append(float(cr))
        b_k[key].append(float(ck))

    keys = sorted(b_r)
    grp_r = np.asarray([sum(b_r[k]) / len(b_r[k]) for k in keys], dtype=np.float64)
    grp_k = np.asarray([sum(b_k[k]) / len(b_k[k]) for k in keys], dtype=np.float64)
    denom_obs = float(np.sum(grp_k))
    if denom_obs <= 0.0:
        return {
            "status": "zero_denom",
            "rho": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_gids": len(keys),
            "zero_denom_boot_count": n_boot,
            "ci_level": float(ci_level),
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    rho_obs = float(np.sum(grp_r) / denom_obs)
    rng = np.random.default_rng(seed)
    ng = len(keys)
    ratios: list[float] = []
    zero_denom_count = 0
    chunk = 2000
    for start in range(0, n_boot, chunk):
        cnt = min(chunk, n_boot - start)
        idx = rng.integers(0, ng, size=(cnt, ng))
        sum_r = np.sum(grp_r[idx], axis=1)
        sum_k = np.sum(grp_k[idx], axis=1)
        zero_mask = sum_k <= 0.0
        zero_denom_count += int(np.sum(zero_mask))
        valid_mask = ~zero_mask
        if np.any(valid_mask):
            ratios.extend((sum_r[valid_mask] / sum_k[valid_mask]).tolist())

    if not ratios:
        return {
            "status": "zero_denom_bootstrap",
            "rho": rho_obs,
            "ci_lo": None,
            "ci_hi": None,
            "n_gids": ng,
            "zero_denom_boot_count": zero_denom_count,
            "ci_level": float(ci_level),
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    alpha = 1.0 - float(ci_level)
    arr_ratios = np.asarray(ratios, dtype=np.float64)
    return {
        "status": "ok",
        "rho": rho_obs,
        "ci_lo": float(np.quantile(arr_ratios, alpha / 2.0)),
        "ci_hi": float(np.quantile(arr_ratios, 1.0 - alpha / 2.0)),
        "n_gids": ng,
        "zero_denom_boot_count": zero_denom_count,
        "ci_level": float(ci_level),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def exact_binomial_cert_pass_prob(
    n_cal: int,
    q: float,
    r: float,
    *,
    alpha: float = 0.10,
    delta: float = 0.10,
    m_hyp: int = 80,
) -> float:
    """Compute exact certification probability under n ~ Bin(N_cal, q) and Clopper-Pearson UCB <= alpha.

    Zero-accept outcomes (n = 0) never receive a certificate and contribute 0.
    """
    if n_cal <= 0 or q <= 0.0:
        return 0.0
    level = float(delta) / float(max(1, m_hyp))
    n_arr = np.arange(1, n_cal + 1, dtype=np.int64)
    # One-sided Clopper-Pearson UCB(b, n, level) <= alpha <=> P(Bin(n, alpha) <= b) <= level.
    b_max = binom.ppf(level, n_arr, alpha).astype(np.int64)
    over = binom.cdf(b_max, n_arr, alpha) > level + 1e-12
    b_max = np.where(over, b_max - 1, b_max)
    valid = b_max >= 0
    cond_pass = np.where(valid, binom.cdf(np.maximum(0, b_max), n_arr, r), 0.0)
    pmf = binom.pmf(n_arr, n_cal, min(1.0, max(0.0, float(q))))
    return float(pmf @ cond_pass)
