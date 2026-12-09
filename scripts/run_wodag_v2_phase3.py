"""Phase 3 (#59): Zero-API-cost deep mechanism diagnostics, sensitivity plateau, and error taxonomy."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from ricl_experiment.evaluation.trustworthy import TrustworthyItem, compute_risk_coverage_curve
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.wodag_v2 import (
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    compute_decoupled_confidence,
    compute_tie_averaged_aurc,
    ensure_canonical_answers,
    pre_canonicalize_records,
    route_hetero_problem,
)

DEFAULT_GATE0A_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\gate0a_autodl")
DEFAULT_STAGE2_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\stage2_prm")
DEFAULT_PHASE0_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase0")
DEFAULT_OUT_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase3")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _compute_ece_brier(probs: list[float], labels: list[int], n_bins: int = 10) -> dict[str, Any]:
    """Compute equal-width 10-bin ECE and Brier score."""
    if not probs:
        return {"n": 0, "ece": None, "brier": None, "bins": []}
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, Any]] = []
    n = len(p)
    for bi in range(n_bins):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        if bi == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_info.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "avg_conf": None, "avg_acc": None})
            continue
        avg_c = float(np.mean(p[mask]))
        avg_a = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(avg_a - avg_c)
        bins_info.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": cnt,
                "avg_conf": round(avg_c, 4),
                "avg_acc": round(avg_a, 4),
            }
        )
    au = compute_auroc(p.tolist(), [0 if yi == 1 else 1 for yi in labels])
    return {
        "n": n,
        "pos_rate": round(float(np.mean(y)), 4),
        "ece": round(float(ece), 5),
        "brier": round(brier, 5),
        "auroc": round(float(au), 4) if au is not None else None,
        "bins": bins_info,
    }


def _pair_error_stats(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Compute Yule's Q, Phi correlation, conditional co-error, and same-wrong-answer rate."""
    n11 = n10 = n01 = n00 = 0
    same_wrong = 0
    for ti, tj in pairs:
        ei = 0 if ti.get("correct") else 1
        ej = 0 if tj.get("correct") else 1
        if ei == 1 and ej == 1:
            n11 += 1
            ci = ti.get("canonical_answer")
            cj = tj.get("canonical_answer")
            if ci is not None and cj is not None and ci == cj:
                same_wrong += 1
        elif ei == 1 and ej == 0:
            n10 += 1
        elif ei == 0 and ej == 1:
            n01 += 1
        else:
            n00 += 1

    total = len(pairs)
    ad = n11 * n00
    bc = n10 * n01
    yule_q = (ad - bc) / (ad + bc) if (ad + bc) > 0 else 0.0
    denom_phi = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    phi = (n11 * n00 - n10 * n01) / denom_phi if denom_phi > 0 else 0.0

    # Symmetrized conditional P(err_other = 1 | err_one = 1) = 2*n11 / (2*n11 + n10 + n01)
    err_marg_hits = 2 * n11 + n10 + n01
    cond_err = (2.0 * n11) / err_marg_hits if err_marg_hits > 0 else 0.0
    err_rate_i = (n11 + n10) / max(1, total)
    err_rate_j = (n11 + n01) / max(1, total)
    indep_joint = err_rate_i * err_rate_j
    obs_joint = n11 / max(1, total)

    return {
        "n_pairs": total,
        "n11_both_wrong": n11,
        "n10": n10,
        "n01": n01,
        "n00_both_right": n00,
        "yule_Q": round(float(yule_q), 4),
        "phi_r": round(float(phi), 4),
        "obs_joint_wrong_rate": round(obs_joint, 4),
        "indep_expected_joint_wrong_rate": round(indep_joint, 4),
        "joint_wrong_lift_vs_indep": round(obs_joint / max(1e-9, indep_joint), 3),
        "cond_co_error_prob": round(cond_err, 4),
        "same_wrong_answer_joint_rate": round(same_wrong / max(1, total), 4),
        "same_wrong_given_both_wrong": round(same_wrong / max(1, n11), 4),
    }


def _module1_error_correlation_and_cw(
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    fam_a_label: str,
    fam_b_label: str,
    score_fn: Any,
    *,
    n_perms: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Module 1: Within-family vs cross-family error correlation and Confident-Wrong rates."""
    within_a_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    within_b_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    cross_ab_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for pid in pids:
        atr = fam_a_by_pid[pid]
        btr = fam_b_by_pid[pid]
        for i in range(len(atr)):
            for j in range(i + 1, len(atr)):
                within_a_pairs.append((atr[i], atr[j]))
        for i in range(len(btr)):
            for j in range(i + 1, len(btr)):
                within_b_pairs.append((btr[i], btr[j]))
        for ta in atr:
            for tb in btr:
                cross_ab_pairs.append((ta, tb))

    within_all_pairs = within_a_pairs + within_b_pairs

    # CW rates under multiple methods across Monte Carlo permutations
    rng = random.Random(seed)
    cfg_v2 = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)
    cfg_ung = RoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, conf_rule="CARE", lam=0.5)

    m_stats: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())

    def _record_cw(mname: str, trs: list[dict[str, Any]], has_ans: bool, correct: bool, conf: float) -> None:
        m_stats[mname]["n"] += 1
        is_wrong = not (has_ans and correct)
        if is_wrong:
            m_stats[mname]["wrong"] += 1
        # Unanimous non-truncated wrong
        cans = ensure_canonical_answers(trs)
        valid_c = [c for t, c in zip(trs, cans) if (not t.get("is_length_truncated")) and (c is not None)]
        is_unanimous_wrong = len(valid_c) == len(trs) and len(set(valid_c)) == 1 and is_wrong
        # High-confidence wrong at threshold 0.50 / 0.70 / 0.80
        if is_unanimous_wrong:
            m_stats[mname]["unanimous_wrong"] += 1
        if is_wrong and conf >= 0.50:
            m_stats[mname]["cw_ge_0.50"] += 1
        if is_wrong and conf >= 0.70:
            m_stats[mname]["cw_ge_0.70"] += 1
        if is_wrong and conf >= 0.80:
            m_stats[mname]["cw_ge_0.80"] += 1

    for _ in range(n_perms):
        for pid in pids:
            a_tr = list(fam_a_by_pid[pid])
            b_tr = list(fam_b_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            a_k2, b_k2 = a_k4[:2], b_k4[:2]

            for mname, trs in (
                (f"Homo_{fam_a_label}_K4_SC", a_k4),
                (f"Homo_{fam_b_label}_K4_SC", b_k4),
                ("Hetero_K4_SC", a_k2 + b_k2),
                ("Hetero_K8_SC", a_k4 + b_k4),
            ):
                res, conf = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
                _record_cw(mname, trs, res["majority_answer"] is not None, bool(res["majority_correct"]), conf)

            for mname, trs in (
                (f"Homo_{fam_a_label}_K4+Tri", a_k4),
                (f"Homo_{fam_b_label}_K4+Tri", b_k4),
                ("Hetero_K8+Tri", a_k4 + b_k4),
            ):
                ws = [score_fn(t) for t in trs]
                res, conf = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
                _record_cw(mname, trs, res["majority_answer"] is not None, bool(res["majority_correct"]), conf)

            ung = route_hetero_problem(a_k4, b_k4, lambda t: 1.0 if not t.get("skip_prm") else 0.0, cfg_ung)
            sel_ung = (
                [a_k4[0], b_k4[0]] if ung.exit_tier == 1 else (a_k4[:2] + b_k4[:2] if ung.exit_tier == 2 else a_k4 + b_k4)
            )
            _record_cw("Adap2to4to8_Ungated_SC", sel_ung, ung.has_answer, ung.correct, ung.confidence)

            v2 = route_hetero_problem(a_k4, b_k4, score_fn, cfg_v2)
            sel_v2 = (
                [a_k4[0], b_k4[0]] if v2.exit_tier == 1 else (a_k4[:2] + b_k4[:2] if v2.exit_tier == 2 else a_k4 + b_k4)
            )
            _record_cw("RiCL_woDAG_v2+Hybrid_Tri_16d", sel_v2, v2.has_answer, v2.correct, v2.confidence)

    cw_summary = {}
    for mname, cnt in m_stats.items():
        n = max(1, cnt["n"])
        cw_summary[mname] = {
            "err_rate": round(cnt["wrong"] / n, 4),
            "unanimous_wrong_rate": round(cnt["unanimous_wrong"] / n, 4),
            "cw_ge_0.50_rate": round(cnt["cw_ge_0.50"] / n, 4),
            "cw_ge_0.70_rate": round(cnt["cw_ge_0.70"] / n, 4),
            "cw_ge_0.80_rate": round(cnt["cw_ge_0.80"] / n, 4),
        }

    return {
        "pair_correlation": {
            f"within_{fam_a_label}": _pair_error_stats(within_a_pairs),
            f"within_{fam_b_label}": _pair_error_stats(within_b_pairs),
            "within_family_pooled": _pair_error_stats(within_all_pairs),
            "cross_family": _pair_error_stats(cross_ab_pairs),
        },
        "confident_wrong_rates": cw_summary,
    }


def _module2_tier_breakdown(
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    fam_a_label: str,
    fam_b_label: str,
    score_fn: Any,
    *,
    n_perms: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Module 2: Tier 1 / Tier 2 / Tier 3 bucket breakdown of accuracy & token savings."""
    rng = random.Random(seed)
    cfg = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)

    buckets: dict[int, dict[str, list[float]]] = {
        1: collections.defaultdict(list),
        2: collections.defaultdict(list),
        3: collections.defaultdict(list),
    }
    group_buckets: dict[int, dict[str, list[float]]] = {
        1: collections.defaultdict(list),
        2: collections.defaultdict(list),
        3: collections.defaultdict(list),
    }

    for _ in range(n_perms):
        for pid in pids:
            a_tr = list(fam_a_by_pid[pid])
            b_tr = list(fam_b_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]

            v2 = route_hetero_problem(a_k4, b_k4, score_fn, cfg)
            res_a, _ = compute_decoupled_confidence(a_k4, [1.0] * 4, rule="CARE", lam=0.5)
            res_b, _ = compute_decoupled_confidence(b_k4, [1.0] * 4, rule="CARE", lam=0.5)
            res_k8, _ = compute_decoupled_confidence(a_k4 + b_k4, [1.0] * 8, rule="CARE", lam=0.5)

            tok_a = sum(int(t["total_tokens"]) for t in a_k4)
            tok_b = sum(int(t["total_tokens"]) for t in b_k4)
            tok_k8 = tok_a + tok_b

            acc_v2 = 1.0 if (v2.has_answer and v2.correct) else 0.0
            acc_a = 1.0 if (res_a["majority_answer"] is not None and res_a["majority_correct"]) else 0.0
            acc_b = 1.0 if (res_b["majority_answer"] is not None and res_b["majority_correct"]) else 0.0
            acc_k8 = 1.0 if (res_k8["majority_answer"] is not None and res_k8["majority_correct"]) else 0.0

            bk = buckets[v2.exit_tier]
            bk["v2_acc"].append(acc_v2)
            bk["fam_a_acc"].append(acc_a)
            bk["fam_b_acc"].append(acc_b)
            bk["k8_acc"].append(acc_k8)
            bk["k"].append(float(v2.k_used))
            bk["v2_tok"].append(float(v2.total_tokens))
            bk["fam_a_tok"].append(float(tok_a))
            bk["fam_b_tok"].append(float(tok_b))
            bk["k8_tok"].append(float(tok_k8))

            # Question-group record for cluster-level check
            gb = group_buckets[v2.exit_tier]
            gid = str(a_k4[0]["question_group_id"])
            gb[f"{gid}::v2"].append(acc_v2)
            gb[f"{gid}::b"].append(acc_b)

    total_n = n_perms * len(pids)
    tier_out = {}
    for tier in (1, 2, 3):
        bk = buckets[tier]
        n_b = len(bk["v2_acc"])
        if n_b == 0:
            tier_out[f"Tier_{tier}"] = {"count": 0, "share": 0.0}
            continue
        share = n_b / total_n
        v2_acc = float(np.mean(bk["v2_acc"]))
        fa_acc = float(np.mean(bk["fam_a_acc"]))
        fb_acc = float(np.mean(bk["fam_b_acc"]))
        k8_acc = float(np.mean(bk["k8_acc"]))
        v2_tok = float(np.mean(bk["v2_tok"]))
        fb_tok = float(np.mean(bk["fam_b_tok"]))
        k8_tok = float(np.mean(bk["k8_tok"]))

        # Cluster-averaged accuracy over distinct question_groups hitting this tier
        gids_in_tier = sorted({k.rsplit("::", 1)[0] for k in group_buckets[tier]})
        grp_v2_acc = float(np.mean([np.mean(group_buckets[tier][f"{g}::v2"]) for g in gids_in_tier])) if gids_in_tier else 0.0
        grp_fb_acc = float(np.mean([np.mean(group_buckets[tier][f"{g}::b"]) for g in gids_in_tier])) if gids_in_tier else 0.0

        tier_out[f"Tier_{tier}"] = {
            "count": n_b,
            "share": round(share, 4),
            "n_question_groups_touched": len(gids_in_tier),
            "avg_k": round(float(np.mean(bk["k"])), 2),
            "v2_acc": round(v2_acc, 4),
            f"homo_{fam_a_label}_acc": round(fa_acc, 4),
            f"homo_{fam_b_label}_acc": round(fb_acc, 4),
            "hetero_k8_acc": round(k8_acc, 4),
            f"delta_acc_vs_{fam_b_label}_pp": round((v2_acc - fb_acc) * 100.0, 2),
            "delta_acc_vs_k8_pp": round((v2_acc - k8_acc) * 100.0, 2),
            f"weighted_acc_contrib_vs_{fam_b_label}_pp": round(share * (v2_acc - fb_acc) * 100.0, 3),
            "group_avg_v2_acc": round(grp_v2_acc, 4),
            f"group_avg_{fam_b_label}_acc": round(grp_fb_acc, 4),
            "v2_avg_tok": round(v2_tok, 1),
            f"homo_{fam_b_label}_avg_tok": round(fb_tok, 1),
            "hetero_k8_avg_tok": round(k8_tok, 1),
            f"tok_save_pct_vs_{fam_b_label}": round((v2_tok - fb_tok) / max(1.0, fb_tok) * 100.0, 2),
            "tok_save_pct_vs_k8": round((v2_tok - k8_tok) / max(1.0, k8_tok) * 100.0, 2),
            f"weighted_tok_delta_vs_{fam_b_label}": round(share * (v2_tok - fb_tok), 1),
        }
    return tier_out


def _precompute_tier_outcomes_for_grid(
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    score_fn: Any,
    *,
    tier2_min_votes: int = 3,
    conf_rule: str = "WinSum_over_K",
    lam: float = 0.5,
    n_perms: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Precompute exact per-(perm, pid) Tier1/Tier2/Tier3 statistics so 9x9 grid takes <5s and is 100% exact."""
    rng = random.Random(seed)
    n_p = len(pids)
    total = n_perms * n_p

    t1_ok = np.zeros(total, dtype=bool)
    t1_min = np.full(total, -1.0, dtype=np.float64)
    t1_corr = np.zeros(total, dtype=np.float64)
    t1_has = np.zeros(total, dtype=bool)
    t1_conf = np.zeros(total, dtype=np.float64)
    t1_tok = np.zeros(total, dtype=np.float64)

    t2_votes_ok = np.zeros(total, dtype=bool)
    t2_mean_win = np.full(total, -1.0, dtype=np.float64)
    t2_corr = np.zeros(total, dtype=np.float64)
    t2_has = np.zeros(total, dtype=bool)
    t2_conf = np.zeros(total, dtype=np.float64)
    t2_tok = np.zeros(total, dtype=np.float64)

    t3_corr = np.zeros(total, dtype=np.float64)
    t3_has = np.zeros(total, dtype=bool)
    t3_conf = np.zeros(total, dtype=np.float64)
    t3_tok = np.zeros(total, dtype=np.float64)

    baseline_b_acc = []
    baseline_b_tok = []

    idx = 0
    for _ in range(n_perms):
        b_accs = []
        b_toks = []
        for pid in pids:
            a_tr = list(fam_a_by_pid[pid])
            b_tr = list(fam_b_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]

            # Baseline Family B K=4 SC
            res_b, _ = compute_decoupled_confidence(b_k4, [1.0] * 4, rule="CARE", lam=lam)
            b_accs.append(1.0 if (res_b["majority_answer"] is not None and res_b["majority_correct"]) else 0.0)
            b_toks.append(float(sum(int(t["total_tokens"]) for t in b_k4)))

            # Tier 1 candidate
            pair = [a_k4[0], b_k4[0]]
            c0, c1 = ensure_canonical_answers(pair)
            both_ok = (
                (not pair[0].get("is_length_truncated"))
                and (c0 is not None)
                and (not pair[0].get("skip_prm"))
                and (not pair[1].get("is_length_truncated"))
                and (c1 is not None)
                and (not pair[1].get("skip_prm"))
            )
            if both_ok and c0 == c1:
                t1_ok[idx] = True
                t1_min[idx] = min(score_fn(pair[0]), score_fn(pair[1]))
                w1 = [score_fn(t) if not t.get("skip_prm") else 0.0 for t in pair]
                r1, cf1 = compute_decoupled_confidence(pair, w1, rule=conf_rule, lam=lam)
                t1_has[idx] = r1["majority_answer"] is not None
                t1_corr[idx] = 1.0 if (r1["majority_answer"] is not None and r1["majority_correct"]) else 0.0
                t1_conf[idx] = float(cf1)
                t1_tok[idx] = float(sum(int(t["total_tokens"]) for t in pair))

            # Tier 2 candidate
            k4_pool = a_k4[:2] + b_k4[:2]
            k4_cans = ensure_canonical_answers(k4_pool)
            valid_c4 = [
                can
                for t, can in zip(k4_pool, k4_cans)
                if (not t.get("is_length_truncated")) and (can is not None) and (not t.get("skip_prm"))
            ]
            counts4 = collections.Counter(valid_c4)
            top_ans, top_cnt = counts4.most_common(1)[0] if counts4 else (None, 0)
            if top_ans is not None and top_cnt >= tier2_min_votes:
                win_sc = [
                    score_fn(t)
                    for t, can in zip(k4_pool, k4_cans)
                    if (not t.get("is_length_truncated")) and (can is not None) and (not t.get("skip_prm")) and can == top_ans
                ]
                t2_votes_ok[idx] = True
                t2_mean_win[idx] = sum(win_sc) / max(1, len(win_sc))
                w2 = [score_fn(t) if not t.get("skip_prm") else 0.0 for t in k4_pool]
                r2, cf2 = compute_decoupled_confidence(k4_pool, w2, rule=conf_rule, lam=lam)
                t2_has[idx] = r2["majority_answer"] is not None
                t2_corr[idx] = 1.0 if (r2["majority_answer"] is not None and r2["majority_correct"]) else 0.0
                t2_conf[idx] = float(cf2)
                t2_tok[idx] = float(sum(int(t["total_tokens"]) for t in k4_pool))

            # Tier 3 fallback
            k8_pool = a_k4 + b_k4
            w3 = [score_fn(t) if not t.get("skip_prm") else 0.0 for t in k8_pool]
            r3, cf3 = compute_decoupled_confidence(k8_pool, w3, rule=conf_rule, lam=lam)
            t3_has[idx] = r3["majority_answer"] is not None
            t3_corr[idx] = 1.0 if (r3["majority_answer"] is not None and r3["majority_correct"]) else 0.0
            t3_conf[idx] = float(cf3)
            t3_tok[idx] = float(sum(int(t["total_tokens"]) for t in k8_pool))
            idx += 1

        baseline_b_acc.append(float(np.mean(b_accs)))
        baseline_b_tok.append(float(np.mean(b_toks)))

    return {
        "n_perms": n_perms,
        "n_problems": n_p,
        "b_acc": float(np.mean(baseline_b_acc)),
        "b_tok": float(np.mean(baseline_b_tok)),
        "t1_ok": t1_ok,
        "t1_min": t1_min,
        "t1_corr": t1_corr,
        "t1_has": t1_has,
        "t1_conf": t1_conf,
        "t1_tok": t1_tok,
        "t2_votes_ok": t2_votes_ok,
        "t2_mean_win": t2_mean_win,
        "t2_corr": t2_corr,
        "t2_has": t2_has,
        "t2_conf": t2_conf,
        "t2_tok": t2_tok,
        "t3_corr": t3_corr,
        "t3_has": t3_has,
        "t3_conf": t3_conf,
        "t3_tok": t3_tok,
    }


def _eval_grid_point(pre: dict[str, Any], tau1: float, tau2: float) -> dict[str, Any]:
    use_t1 = pre["t1_ok"] & (pre["t1_min"] >= tau1)
    use_t2 = (~use_t1) & pre["t2_votes_ok"] & (pre["t2_mean_win"] >= tau2)
    use_t3 = (~use_t1) & (~use_t2)

    corr = np.where(use_t1, pre["t1_corr"], np.where(use_t2, pre["t2_corr"], pre["t3_corr"]))
    has = np.where(use_t1, pre["t1_has"], np.where(use_t2, pre["t2_has"], pre["t3_has"]))
    conf = np.where(use_t1, pre["t1_conf"], np.where(use_t2, pre["t2_conf"], pre["t3_conf"]))
    tok = np.where(use_t1, pre["t1_tok"], np.where(use_t2, pre["t2_tok"], pre["t3_tok"]))
    k_used = np.where(use_t1, 2.0, np.where(use_t2, 4.0, 8.0))

    n_perms = pre["n_perms"]
    n_p = pre["n_problems"]
    aurcs = []
    for d_i in range(n_perms):
        s, e = d_i * n_p, (d_i + 1) * n_p
        its = [
            TrustworthyItem(str(j), "g", "m", bool(has[s + j]), bool(corr[s + j] > 0.5), float(conf[s + j]), int(tok[s + j]))
            for j in range(n_p)
        ]
        aurcs.append(compute_tie_averaged_aurc(its))

    acc = float(np.mean(corr))
    avg_tok = float(np.mean(tok))
    avg_k = float(np.mean(k_used))
    strict_win = (acc > pre["b_acc"]) and (avg_tok < pre["b_tok"])
    ge_win = (acc >= pre["b_acc"]) and (avg_tok <= pre["b_tok"])
    return {
        "tau1": round(tau1, 2),
        "tau2": round(tau2, 2),
        "acc": round(acc, 4),
        "aurc": round(float(np.mean(aurcs)), 5),
        "avg_k": round(avg_k, 2),
        "avg_tok": round(avg_tok, 1),
        "tier1_rate": round(float(np.mean(use_t1)), 4),
        "tier2_rate": round(float(np.mean(use_t2)), 4),
        "tier3_rate": round(float(np.mean(use_t3)), 4),
        "beats_strong_homo_acc_and_tok": bool(strict_win),
        "non_inferior_acc_and_tok": bool(ge_win),
    }


def _module3_sensitivity(
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    score_fn: Any,
    *,
    n_perms: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Module 3: 9x9 (tau1, tau2) plateau grid + tier2_min_votes & CARE lambda sweeps."""
    taus = [round(0.30 + 0.05 * i, 2) for i in range(9)]
    pre3 = _precompute_tier_outcomes_for_grid(pids, fam_a_by_pid, fam_b_by_pid, score_fn, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5, n_perms=n_perms, seed=seed)

    # Exactness spot-check against route_hetero_problem on perm 0
    rng_chk = random.Random(seed)
    cfg_chk = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)
    for j, pid in enumerate(pids):
        a_tr = list(fam_a_by_pid[pid])
        b_tr = list(fam_b_by_pid[pid])
        rng_chk.shuffle(a_tr)
        rng_chk.shuffle(b_tr)
        v2_ref = route_hetero_problem(a_tr[:4], b_tr[:4], score_fn, cfg_chk)
        use1 = bool(pre3["t1_ok"][j] and pre3["t1_min"][j] >= 0.50)
        use2 = bool((not use1) and pre3["t2_votes_ok"][j] and pre3["t2_mean_win"][j] >= 0.50)
        et = 1 if use1 else (2 if use2 else 3)
        assert et == v2_ref.exit_tier

    grid: list[dict[str, Any]] = []
    for t1 in taus:
        for t2 in taus:
            grid.append(_eval_grid_point(pre3, t1, t2))

    n_strict = sum(1 for g in grid if g["beats_strong_homo_acc_and_tok"])
    n_noninf = sum(1 for g in grid if g["non_inferior_acc_and_tok"])
    locked_cell = next(g for g in grid if abs(g["tau1"] - 0.50) < 1e-6 and abs(g["tau2"] - 0.50) < 1e-6)
    best_acc_cell = max(grid, key=lambda g: (g["acc"], -g["avg_tok"]))
    best_aurc_cell = min(grid, key=lambda g: (g["aurc"], g["avg_tok"]))

    # tier2_min_votes ablation at locked tau1=0.50, tau2=0.50
    min_votes_ablation = []
    for mv in (2, 3, 4):
        prem = pre3 if mv == 3 else _precompute_tier_outcomes_for_grid(pids, fam_a_by_pid, fam_b_by_pid, score_fn, tier2_min_votes=mv, conf_rule="WinSum_over_K", lam=0.5, n_perms=n_perms, seed=seed)
        row = _eval_grid_point(prem, 0.50, 0.50)
        row["tier2_min_votes"] = mv
        min_votes_ablation.append(row)

    # CARE lambda sensitivity
    lam_ablation = []
    for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
        prel = pre3 if abs(lam - 0.50) < 1e-9 else _precompute_tier_outcomes_for_grid(pids, fam_a_by_pid, fam_b_by_pid, score_fn, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=lam, n_perms=n_perms, seed=seed)
        row = _eval_grid_point(prel, 0.50, 0.50)
        row["lam"] = lam
        lam_ablation.append(row)

    return {
        "strong_homo_ref": {"acc": round(pre3["b_acc"], 4), "avg_tok": round(pre3["b_tok"], 1)},
        "taus": taus,
        "n_grid_cells": len(grid),
        "strict_win_count": n_strict,
        "strict_win_pct": round(100.0 * n_strict / len(grid), 1),
        "non_inferior_count": n_noninf,
        "non_inferior_pct": round(100.0 * n_noninf / len(grid), 1),
        "locked_tau_0.50_0.50": locked_cell,
        "best_acc_cell": best_acc_cell,
        "best_aurc_cell": best_aurc_cell,
        "grid_9x9": grid,
        "tier2_min_votes_ablation": min_votes_ablation,
        "care_lambda_ablation": lam_ablation,
    }


def _module4_calibration_and_rc(
    meta: list[dict[str, Any]],
    wmaps: dict[str, dict[str, float]],
    hard201_pids: list[str],
    ds_by_pid: dict[str, list[dict[str, Any]]],
    q38_by_pid: dict[str, list[dict[str, Any]]],
    ds1017_by_pid: dict[str, list[dict[str, Any]]],
    *,
    n_perms: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Module 4: ECE / Brier / AUROC and Risk-Coverage curves (trace-level & problem-level)."""
    verifiers = ("Stage0_last", "Stage2A_16d", "Stage2B_ep1", "Hybrid_Tri_16d")
    cov_grid = tuple(round(0.10 + 0.05 * i, 2) for i in range(19))

    # Trace-level calibration on Hard-201 valid traces and DS-1017 valid traces
    h201_set = set(hard201_pids)
    h201_valid = [r for r in meta if (not r["skip_prm"]) and r["cohort"] in ("deepseek", "qwen3_8") and r["problem_id"] in h201_set]
    ds1017_valid = [r for r in meta if (not r["skip_prm"]) and r["cohort"] == "ds1017"]

    trace_calib: dict[str, dict[str, Any]] = {"Hard201_traces": {}, "DS1017_traces": {}}
    for slice_name, rows in (("Hard201_traces", h201_valid), ("DS1017_traces", ds1017_valid)):
        labels = [1 if r["correct"] else 0 for r in rows]
        for v in verifiers:
            probs = [float(wmaps[v][r["trace_key"]]) for r in rows]
            trace_calib[slice_name][v] = _compute_ece_brier(probs, labels)

    # Problem-level calibration & Risk-Coverage on Hard-201 (first 20 perms pooled for crisp ECE + 100 perms for RC)
    rng = random.Random(seed)
    prob_items: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
    cfg_template = lambda rule: RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule=rule, lam=0.5)

    for _ in range(n_perms):
        for pid in hard201_pids:
            a_tr = list(ds_by_pid[pid])
            b_tr = list(q38_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])

            # Homo Q38 K4 SC
            rsc, csc = compute_decoupled_confidence(b_k4, [1.0] * 4, rule="CARE", lam=0.5)
            prob_items["Homo_Q38_K4_SC"].append(
                TrustworthyItem(pid, gid, "Homo_Q38_K4_SC", rsc["majority_answer"] is not None, bool(rsc["majority_correct"]), csc, 0)
            )
            for v in verifiers:
                wm = wmaps[v]
                sfn = lambda t, _wm=wm: 0.0 if t.get("skip_prm") else float(_wm.get(str(t["trace_key"]), 0.0))
                res_v = route_hetero_problem(a_k4, b_k4, sfn, cfg_template("WinSum_over_K"))
                prob_items[f"RiCL_{v}+WinSum"].append(
                    TrustworthyItem(pid, gid, f"RiCL_{v}+WinSum", res_v.has_answer, res_v.correct, res_v.confidence, res_v.total_tokens)
                )
            # Also Hybrid_Tri_16d with CARE vs CARE_x_WinMeanP vs WinSum_over_K
            wm_tri = wmaps["Hybrid_Tri_16d"]
            sfn_tri = lambda t: 0.0 if t.get("skip_prm") else float(wm_tri.get(str(t["trace_key"]), 0.0))
            for rname in ("CARE", "CARE_x_WinMeanP"):
                res_c = route_hetero_problem(a_k4, b_k4, sfn_tri, cfg_template(rname))
                prob_items[f"RiCL_Hybrid_Tri_16d+{rname}"].append(
                    TrustworthyItem(pid, gid, rname, res_c.has_answer, res_c.correct, res_c.confidence, res_c.total_tokens)
                )

    h201_prob_calib: dict[str, Any] = {}
    for mname, its in prob_items.items():
        probs = [float(x.confidence) if x.has_answer else 0.0 for x in its]
        labels = [1 if (x.has_answer and x.correct) else 0 for x in its]
        cal = _compute_ece_brier(probs, labels)
        cal["aurc"] = round(compute_tie_averaged_aurc(its), 5)
        rc = compute_risk_coverage_curve(its, coverage_grid=cov_grid)
        cal["risk_coverage_grid"] = {
            k: round(float(v["selective_risk"]), 5) if v.get("selective_risk") is not None else None
            for k, v in rc["grid"].items()
        }
        h201_prob_calib[mname] = cal

    # DS-1017 single-family K=8 problem-level calibration (optional)
    ds1017_prob_calib: dict[str, Any] = {}
    if ds1017_by_pid:
        ds1017_prob_items: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
        for pid in sorted(ds1017_by_pid):
            trs = ds1017_by_pid[pid]
            gid = str(trs[0]["question_group_id"])
            rsc, csc = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
            ds1017_prob_items["DS1017_SC_CARE"].append(
                TrustworthyItem(pid, gid, "DS1017_SC_CARE", rsc["majority_answer"] is not None, bool(rsc["majority_correct"]), csc, 0)
            )
            for v in verifiers:
                wm = wmaps[v]
                ws = [0.0 if t.get("skip_prm") else float(wm.get(str(t["trace_key"]), 0.0)) for t in trs]
                rv, cv = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
                ds1017_prob_items[f"DS1017_{v}+WinSum"].append(
                    TrustworthyItem(pid, gid, v, rv["majority_answer"] is not None, bool(rv["majority_correct"]), cv, 0)
                )

        for mname, its in ds1017_prob_items.items():
            probs = [float(x.confidence) if x.has_answer else 0.0 for x in its]
            labels = [1 if (x.has_answer and x.correct) else 0 for x in its]
            cal = _compute_ece_brier(probs, labels)
            cal["aurc"] = round(compute_tie_averaged_aurc(its), 5)
            rc = compute_risk_coverage_curve(its, coverage_grid=cov_grid)
            cal["risk_coverage_grid"] = {
                k: round(float(v["selective_risk"]), 5) if v.get("selective_risk") is not None else None
                for k, v in rc["grid"].items()
            }
            ds1017_prob_calib[mname] = cal

    return {
        "trace_level": trace_calib,
        "hard201_problem_level": h201_prob_calib,
        "ds1017_problem_level": ds1017_prob_calib,
    }


def _classify_failure(
    v2_res: Any,
    pool_traces: list[dict[str, Any]],
) -> str:
    if v2_res.exit_tier == 1:
        return "Tier1_FalseEarlyStop"
    if v2_res.exit_tier == 2:
        return "Tier2_FalseEarlyStop"
    if not v2_res.has_answer:
        return "ExtractionOrFormatFailure"
    has_correct_valid = any(bool(t.get("correct")) and (not t.get("is_length_truncated")) and (t.get("extracted_answer") is not None) for t in pool_traces)
    if has_correct_valid:
        return "Tier3_VerifierSelectionError"
    return "Tier3_OracleMiss"


def _module5_error_taxonomy(
    pids: list[str],
    ds_by_pid: dict[str, list[dict[str, Any]]],
    q38_by_pid: dict[str, list[dict[str, Any]]],
    wmaps: dict[str, dict[str, float]],
    *,
    n_perms: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Module 5: 100-perm failure mode distribution + 30 concrete failure cases for Hard-201."""
    cfg = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)
    wm_tri = wmaps["Hybrid_Tri_16d"]
    score_fn = lambda t: 0.0 if t.get("skip_prm") else float(wm_tri.get(str(t["trace_key"]), 0.0))

    cat_counts: dict[str, int] = collections.Counter()
    total_runs = 0
    total_errors = 0
    cases_draw0: list[dict[str, Any]] = []
    seen_case_keys: set[tuple[str, str]] = set()
    all_cases_pool: list[dict[str, Any]] = []

    rng = random.Random(seed)
    for perm_i in range(n_perms):
        for pid in pids:
            a_tr = list(ds_by_pid[pid])
            b_tr = list(q38_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            total_runs += 1
            v2 = route_hetero_problem(a_k4, b_k4, score_fn, cfg)
            if v2.has_answer and v2.correct:
                continue
            total_errors += 1
            used_pool = [a_k4[0], b_k4[0]] if v2.exit_tier == 1 else (a_k4[:2] + b_k4[:2] if v2.exit_tier == 2 else a_k4 + b_k4)
            cat = _classify_failure(v2, used_pool)
            cat_counts[cat] += 1

            ds_corr_k4 = sum(1 for t in a_k4 if t["correct"])
            q38_corr_k4 = sum(1 for t in b_k4 if t["correct"])
            sel_scores = [round(score_fn(t), 4) for t in used_pool]
            corr_scores = [round(score_fn(t), 4) for t in used_pool if t.get("correct")]
            wrong_scores = [round(score_fn(t), 4) for t in used_pool if not t.get("correct")]
            case = {
                "perm_idx": perm_i,
                "problem_id": pid,
                "source": a_k4[0]["source"],
                "category": cat,
                "exit_tier": v2.exit_tier,
                "k_used": v2.k_used,
                "confidence": round(v2.confidence, 4),
                "selected_answer": v2.selected_answer,
                "ds_correct_of_4": ds_corr_k4,
                "q38_correct_of_4": q38_corr_k4,
                "mean_score_correct": round(float(np.mean(corr_scores)), 4) if corr_scores else None,
                "mean_score_wrong": round(float(np.mean(wrong_scores)), 4) if wrong_scores else None,
                "used_pool_summary": [
                    {
                        "cohort": t["cohort"],
                        "correct": bool(t["correct"]),
                        "trunc": bool(t.get("is_length_truncated")),
                        "ans": t.get("extracted_answer"),
                        "tri": round(score_fn(t), 4),
                        "s0": round(float(wmaps["Stage0_last"].get(t["trace_key"], 0.0)), 4),
                        "s2a": round(float(wmaps["Stage2A_16d"].get(t["trace_key"], 0.0)), 4),
                        "s2b": round(float(wmaps["Stage2B_ep1"].get(t["trace_key"], 0.0)), 4),
                    }
                    for t in used_pool
                ],
                "_n_scores": len(sel_scores),
            }
            if perm_i == 0:
                cases_draw0.append(case)
                seen_case_keys.add((pid, cat))
            elif len(all_cases_pool) < 400 and (pid, cat) not in seen_case_keys:
                all_cases_pool.append(case)
                seen_case_keys.add((pid, cat))

    # Build 30 representative error cases (prioritize draw 0, top up with distinct (pid, cat) from early perms up to 30)
    cases_30 = list(cases_draw0[:30])
    if len(cases_30) < 30:
        # Ensure rare categories like Tier1/Tier2 false early stops are well represented
        extra_sorted = sorted(
            all_cases_pool,
            key=lambda c: (0 if "FalseEarlyStop" in c["category"] or "SelectionError" in c["category"] else 1, c["perm_idx"], c["problem_id"]),
        )
        for c in extra_sorted:
            if len(cases_30) >= 30:
                break
            cases_30.append(c)

    for c in cases_30:
        c.pop("_n_scores", None)

    dist = {}
    for cat in (
        "Tier1_FalseEarlyStop",
        "Tier2_FalseEarlyStop",
        "Tier3_VerifierSelectionError",
        "Tier3_OracleMiss",
        "ExtractionOrFormatFailure",
    ):
        cnt = cat_counts.get(cat, 0)
        dist[cat] = {
            "count_across_perms": cnt,
            "avg_per_201": round(cnt / n_perms, 2),
            "share_of_errors_pct": round(100.0 * cnt / max(1, total_errors), 2),
            "share_of_total_pct": round(100.0 * cnt / max(1, total_runs), 2),
        }

    return {
        "n_perms": n_perms,
        "total_runs": total_runs,
        "total_errors": total_errors,
        "overall_error_rate_pct": round(100.0 * total_errors / max(1, total_runs), 2),
        "draw0_error_count": len(cases_draw0),
        "category_distribution": dist,
        "cases_30": cases_30,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    m1 = report["module1_error_correlation_and_cw"]["pair_correlation"]
    cw = report["module1_error_correlation_and_cw"]["confident_wrong_rates"]
    m2 = report["module2_tier_breakdown"]
    m3 = report["module3_sensitivity"]
    m4h = report["module4_calibration_and_rc"]["hard201_problem_level"]
    m4t = report["module4_calibration_and_rc"]["trace_level"]["Hard201_traces"]
    m5 = report["module5_error_taxonomy"]

    ds_label = report["meta"].get("dataset_label", "Hard-201")
    n_probs = report["meta"].get("n_hard201", 201)
    lines = [
        f"# RiCL-woDAG v2 Phase 3 深度机制诊断报告（#59, {ds_label}, Zero API Cost）",
        "",
        f"- 评估样本：`{ds_label}` (`N={report['meta']['n_hard201']}`，`DeepSeek-v4.1-flash` × `Qwen3.8-flash`，`{report['meta']['n_perms']}` 排列)"
        + (f" + `DS-1017` (`N={report['meta']['n_ds1017']}`)" if report["meta"]["n_ds1017"] > 0 else ""),
        "- 验证器：`Hybrid_Tri_16d`（无前视泄漏 16 维 `Stage 2A` + `Stage 0_last` + `Stage 2B_ep1` 等权 `1/3`）",
        f"- 耗时：`{report['elapsed_s']}s`",
        "",
        "## 1. 同家族 vs 跨家族误差相关性与 CW 发生率",
        "",
        "| 配对域 | 对数 | Yule's Q | Phi (r) | 条件同错率 P(err_j\\|err_i) | 同错同答率 | 联合错率相对独立倍数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("within_DS", "within_Q38", "within_family_pooled", "cross_family"):
        d = m1[k]
        lines.append(
            f"| `{k}` | {d['n_pairs']} | {d['yule_Q']:.4f} | {d['phi_r']:.4f} | {d['cond_co_error_prob']:.4f} | {d['same_wrong_answer_joint_rate']:.4f} | {d['joint_wrong_lift_vs_indep']:.3f}× |"
        )

    lines.extend(
        [
            "",
            "| 策略 | 总错误率 | 全票一致性错误 (Unanimous-Wrong) | CW (conf≥0.50) | CW (conf≥0.70) | CW (conf≥0.80) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, d in cw.items():
        lines.append(
            f"| `{k}` | {d['err_rate']*100:.2f}% | {d['unanimous_wrong_rate']*100:.2f}% | {d['cw_ge_0.50_rate']*100:.2f}% | {d['cw_ge_0.70_rate']*100:.2f}% | {d['cw_ge_0.80_rate']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Tier 1 / Tier 2 / Tier 3 逐层路由分桶拆解",
            "",
            "| 层级 | 题数占比 | 平均 K | v2 Acc | Homo Q38 K=4 Acc | Hetero K=8 Acc | 相对 Q38 Acc 增益 | 净准确度贡献 | v2 Tokens | 相对 Q38 Token 变化 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tk in ("Tier_1", "Tier_2", "Tier_3"):
        d = m2[tk]
        if d.get("count", 0) == 0:
            continue
        lines.append(
            f"| `{tk}` | {d['share']*100:.2f}% | {d['avg_k']:.2f} | {d['v2_acc']:.4f} | {d['homo_Q38_acc']:.4f} | {d['hetero_k8_acc']:.4f} | {d['delta_acc_vs_Q38_pp']:+.2f}pp | {d['weighted_acc_contrib_vs_Q38_pp']:+.3f}pp | {d['v2_avg_tok']:,.1f} | {d['tok_save_pct_vs_Q38']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. 超参敏感性与平坦高原（9×9 网格）",
            "",
            f"- 强同质基线 `Homo_Q38_K4_SC`：`Acc={m3['strong_homo_ref']['acc']:.4f}`, `AvgTok={m3['strong_homo_ref']['avg_tok']:,.1f}`",
            f"- 严格双赢（Acc > 基线 且 Tok < 基线）网格比例：**{m3['strict_win_count']}/{m3['n_grid_cells']} ({m3['strict_win_pct']}%)**",
            f"- 非劣双赢（Acc >= 基线 且 Tok <= 基线）网格比例：**{m3['non_inferior_count']}/{m3['n_grid_cells']} ({m3['non_inferior_pct']}%)**",
            f"- 锁定点 `(0.50, 0.50)`：`Acc={m3['locked_tau_0.50_0.50']['acc']:.4f}`, `AURC={m3['locked_tau_0.50_0.50']['aurc']:.5f}`, `AvgK={m3['locked_tau_0.50_0.50']['avg_k']:.2f}`, `AvgTok={m3['locked_tau_0.50_0.50']['avg_tok']:,.1f}`",
            f"- 网格最优 Acc 点 `({m3['best_acc_cell']['tau1']}, {m3['best_acc_cell']['tau2']})`：`Acc={m3['best_acc_cell']['acc']:.4f}`, `AURC={m3['best_acc_cell']['aurc']:.5f}`, `AvgTok={m3['best_acc_cell']['avg_tok']:,.1f}`",
            "",
            "### `tier2_min_votes` 与 `CARE lambda` 消融",
            "",
            "| 参数设置 | Acc | AURC | Avg K | Avg Tok | Tier1 / Tier2 / Tier3 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in m3["tier2_min_votes_ablation"]:
        lines.append(
            f"| `tier2_min_votes={row['tier2_min_votes']}` | {row['acc']:.4f} | {row['aurc']:.5f} | {row['avg_k']:.2f} | {row['avg_tok']:,.1f} | {row['tier1_rate']*100:.1f}% / {row['tier2_rate']*100:.1f}% / {row['tier3_rate']*100:.1f}% |"
        )
    for row in m3["care_lambda_ablation"]:
        lines.append(
            f"| `CARE_lam={row['lam']}` | {row['acc']:.4f} | {row['aurc']:.5f} | {row['avg_k']:.2f} | {row['avg_tok']:,.1f} | {row['tier1_rate']*100:.1f}% / {row['tier2_rate']*100:.1f}% / {row['tier3_rate']*100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. 校准质量与选择性预测（ECE / Brier / Risk@80）",
            "",
            f"### {ds_label} 单轨迹校准质量",
            "",
            "| 验证器 | N | AUROC | ECE (10-bin) | Brier Score |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for v, d in m4t.items():
        lines.append(f"| `{v}` | {d['n']} | {d['auroc']:.4f} | {d['ece']:.5f} | {d['brier']:.5f} |")

    lines.extend(
        [
            "",
            f"### {ds_label} 题级选择性预测与校准",
            "",
            "| 方法 | AURC | Risk@50% | Risk@80% | Risk@100% | ECE | Brier | AUROC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mname, d in m4h.items():
        rc = d["risk_coverage_grid"]
        lines.append(
            f"| `{mname}` | {d['aurc']:.5f} | {rc.get('0.5', rc.get('0.50'))} | {rc.get('0.8', rc.get('0.80'))} | {rc.get('1.0', rc.get('1.00'))} | {d['ece']:.5f} | {d['brier']:.5f} | {d['auroc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. 失败模式 Error Taxonomy（100 排列分布 + 30 典型病例）",
            "",
            f"- 总体错误率：`{m5['overall_error_rate_pct']}%`（`draw 0` 错题数：`{m5['draw0_error_count']}`，抽取病例数：`{len(m5['cases_30'])}`）",
            "",
            f"| 错误类别 | 每 {n_probs} 题均错题数 | 占总错误比例 | 占全样本比例 |",
            "|---|---:|---:|---:|",
        ]
    )
    for cat, d in m5["category_distribution"].items():
        lines.append(
            f"| `{cat}` | {d['avg_per_201']:.2f} | {d['share_of_errors_pct']:.2f}% | {d['share_of_total_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### 典型错误病例摘录（30 例全表见 `phase3_diagnostics_report.json`）",
            "",
            "| # | Perm | Problem ID | Source | 错误类别 | Tier | Conf | Selected Ans | DS/Q38 对数 |",
            "|---:|---:|---|---|---|---:|---:|---|---:|",
        ]
    )
    for idx, c in enumerate(m5["cases_30"], start=1):
        ans_clean = str(c["selected_answer"]).replace("\r", " ").replace("\n", " ")
        lines.append(
            f"| {idx} | {c['perm_idx']} | `{c['problem_id']}` | {c['source']} | `{c['category']}` | {c['exit_tier']} | {c['confidence']:.4f} | `{ans_clean}` | {c['ds_correct_of_4']}/4, {c['q38_correct_of_4']}/4 |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiCL-woDAG v2 Phase 3 (#59) deep diagnostics.")
    parser.add_argument("--dataset-mode", choices=["hard201", "frozen200"], default="hard201")
    parser.add_argument("--meta", type=Path, default=None)
    parser.add_argument("--stage0", type=Path, default=None)
    parser.add_argument("--stage2a", type=Path, default=None)
    parser.add_argument("--stage2b", type=Path, default=None)
    parser.add_argument("--stage2a-key", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dataset_mode == "frozen200":
        track2_prm = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_track2\prm")
        meta_p = args.meta or (track2_prm / "frozen200_meta.jsonl")
        s0_p = args.stage0 or (track2_prm / "frozen200_stage0_scores.jsonl")
        s2a_p = args.stage2a or (track2_prm / "frozen200_stage2a_16d_scores.jsonl")
        s2b_p = args.stage2b or (track2_prm / "frozen200_stage2b_scores.jsonl")
        s2a_key = args.stage2a_key or "stage2a_prob"
        out_dir = args.out_dir or (DEFAULT_OUT_DIR / "frozen200")
        ds_label = "frozen200"
        json_name = "phase3_frozen200_report.json"
        md_name = "PHASE3_FROZEN200_REPORT.md"
    else:
        meta_p = args.meta or (DEFAULT_GATE0A_DIR / "gate0a_meta.jsonl")
        s0_p = args.stage0 or (DEFAULT_GATE0A_DIR / "gate0a_scores.jsonl")
        s2a_p = args.stage2a or (DEFAULT_PHASE0_DIR / "stage2a_16d_oof5_scores.jsonl")
        s2b_p = args.stage2b or (DEFAULT_STAGE2_DIR / "stage2b_oof5_scores.jsonl")
        s2a_key = args.stage2a_key or "stage2a_oof_prob"
        out_dir = args.out_dir or DEFAULT_OUT_DIR
        ds_label = "Hard-201"
        json_name = "phase3_diagnostics_report.json"
        md_name = "PHASE3_DIAGNOSTICS_REPORT.md"

    t0 = time.time()
    meta = _load_jsonl(meta_p)
    pre_canonicalize_records(meta)
    s0 = {d["trace_key"]: d for d in _load_jsonl(s0_p)}
    s2a = {d["trace_key"]: float(d[s2a_key]) for d in _load_jsonl(s2a_p)}
    s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(s2b_p)}

    wmaps: dict[str, dict[str, float]] = {}
    for vname, mode in (
        ("Stage0_last", "stage0_last"),
        ("Stage2A_16d", "stage2a"),
        ("Stage2B_ep1", "stage2b_ep1"),
        ("Hybrid_Tri_16d", "tri_zero_param"),
    ):
        hv = HybridVerifier(HybridVerifierConfig(mode=mode))
        wmaps[vname] = hv.score_map(stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b)

    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)

    hard201_pids = sorted(set(by_c["deepseek"]) & set(by_c["qwen3_8"]))
    ds1017_pids = sorted(by_c["ds1017"]) if "ds1017" in by_c else []
    tri_wm = wmaps["Hybrid_Tri_16d"]
    tri_sfn = lambda t: 0.0 if t.get("skip_prm") else float(tri_wm.get(str(t["trace_key"]), 0.0))

    print(f"[phase3:{ds_label}] N={len(hard201_pids)}, DS-1017 N={len(ds1017_pids)}, n_perms={args.n_perms}", flush=True)
    m1 = _module1_error_correlation_and_cw(hard201_pids, by_c["deepseek"], by_c["qwen3_8"], "DS", "Q38", tri_sfn, n_perms=args.n_perms, seed=args.seed)
    print(f"[phase3:{ds_label}] module 1 done ({time.time() - t0:.1f}s)", flush=True)

    m2 = _module2_tier_breakdown(hard201_pids, by_c["deepseek"], by_c["qwen3_8"], "DS", "Q38", tri_sfn, n_perms=args.n_perms, seed=args.seed)
    print(f"[phase3:{ds_label}] module 2 done ({time.time() - t0:.1f}s)", flush=True)

    m3 = _module3_sensitivity(hard201_pids, by_c["deepseek"], by_c["qwen3_8"], tri_sfn, n_perms=args.n_perms, seed=args.seed)
    print(f"[phase3:{ds_label}] module 3 (9x9 grid + min_votes + lam) done ({time.time() - t0:.1f}s)", flush=True)

    m4 = _module4_calibration_and_rc(meta, wmaps, hard201_pids, by_c["deepseek"], by_c["qwen3_8"], by_c.get("ds1017", {}), n_perms=args.n_perms, seed=args.seed)
    print(f"[phase3:{ds_label}] module 4 done ({time.time() - t0:.1f}s)", flush=True)

    m5 = _module5_error_taxonomy(hard201_pids, by_c["deepseek"], by_c["qwen3_8"], wmaps, n_perms=args.n_perms, seed=args.seed)
    print(f"[phase3:{ds_label}] module 5 done ({time.time() - t0:.1f}s)", flush=True)

    elapsed = round(time.time() - t0, 2)
    report = {
        "meta": {
            "dataset_label": ds_label,
            "n_hard201": len(hard201_pids),
            "n_ds1017": len(ds1017_pids),
            "n_perms": args.n_perms,
            "seed": args.seed,
            "verifier": "Hybrid_Tri_16d",
        },
        "elapsed_s": elapsed,
        "module1_error_correlation_and_cw": m1,
        "module2_tier_breakdown": m2,
        "module3_sensitivity": m3,
        "module4_calibration_and_rc": m4,
        "module5_error_taxonomy": m5,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / json_name
    md_path = out_dir / md_name
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"[phase3:{ds_label}] wrote {json_path} and {md_path} in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
