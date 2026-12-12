"""CARE partial-identification calibration plugin, 32k->8k/16k/24k prefix simulator, and MC replay."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

import numpy as np

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.evaluation.trustworthy import TrustworthyItem, compute_risk_coverage_curve
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc

from .pool_builder import normalize_care_answer

PREFIX_CAPS = (8192, 12288, 16384, 24576, 32768)


def simulate_trace_at_cap(trace: dict[str, Any], budget_cap: int) -> dict[str, Any]:
    """Simulate truncation behavior at `budget_cap` <= 32768 using autoregressive prefix invariance."""
    out_tok = int(trace.get("output_tokens") or 0)
    reas_tok = int(trace.get("reasoning_tokens") or 0)
    p_tok = int(trace.get("prompt_tokens") or 0)
    was_trunc = bool(trace.get("is_length_truncated"))

    if out_tok > budget_cap or (was_trunc and out_tok >= budget_cap):
        resp = str(trace.get("response_text") or "")
        ans: str | None = None
        if reas_tok < budget_cap and resp and out_tok > reas_tok:
            frac = max(0.0, min(1.0, (budget_cap - reas_tok) / max(1, out_tok - reas_tok)))
            prefix = resp[: max(1, int(len(resp) * frac))]
            ans = normalize_care_answer(extract_final_answer(prefix))
        pid = str(trace.get("problem_id") or "")
        ref = str(trace.get("reference_answer") or "")
        corr = bool(ans and ref and is_answer_correct(pid, ans, ref)) if ref else bool(
            ans and trace.get("extracted_answer") and ans == trace.get("extracted_answer") and trace.get("correct")
        )
        sim_rec = {
            **trace,
            "simulated_cap": budget_cap,
            "output_tokens": budget_cap,
            "total_tokens": p_tok + budget_cap,
            "is_length_truncated": True,
            "is_parse_or_exec_empty": False,
            "extracted_answer": ans,
            "correct": corr,
        }
        sim_rec.pop("canonical_answer", None)
        return sim_rec

    return {
        **trace,
        "simulated_cap": budget_cap,
    }


def compute_care_score(
    traces: list[dict[str, Any]],
    *,
    weights: list[float] | None = None,
    lam: float = 0.5,
) -> dict[str, Any]:
    """Compute partial-identification CARE margin delta_hat = (W1 - W2 - lam * M_trunc) / K.

    Each valid trace contributes its native weight in [0, 1].
    """
    k_total = len(traces)
    if k_total == 0:
        return {
            "majority_answer": None,
            "majority_correct": False,
            "naive_score": 0.0,
            "upper_margin": 0.0,
            "lower_margin": 0.0,
            "care_delta": 0.0,
            "care_conf": 0.0,
            "entropy_valid": 0.0,
            "m_trunc": 0,
            "m_err": 0,
            "k_valid": 0,
            "k_total": 0,
        }

    raw_w = [1.0] * k_total if weights is None else [max(0.0, min(1.0, float(x))) for x in weights]
    norm_answers = [normalize_care_answer(t.get("extracted_answer")) for t in traces]
    if all(
        (not (isinstance(norm_answers[i], str) and norm_answers[i].strip())) or ("canonical_answer" in traces[i])
        for i in range(k_total)
    ):
        canon_map = {
            norm_answers[i].strip(): str(traces[i]["canonical_answer"])
            for i in range(k_total)
            if isinstance(norm_answers[i], str) and norm_answers[i].strip()
        }
    else:
        _, canon_map = _cluster_equivalent_answers(norm_answers)

    valid_idx: list[int] = []
    m_trunc = 0
    m_err = 0
    for idx, t in enumerate(traces):
        ans = norm_answers[idx]
        if isinstance(ans, str) and ans.strip():
            valid_idx.append(idx)
        elif t.get("is_length_truncated"):
            m_trunc += 1
        else:
            m_err += 1

    k_valid = len(valid_idx)
    if k_valid == 0:
        return {
            "majority_answer": None,
            "majority_correct": False,
            "naive_score": 0.0,
            "upper_margin": 0.0,
            "lower_margin": round(-m_trunc / k_total, 6),
            "care_delta": round(-lam * m_trunc / k_total, 6),
            "care_conf": 0.0,
            "entropy_valid": 0.0,
            "m_trunc": m_trunc,
            "m_err": m_err,
            "k_valid": 0,
            "k_total": k_total,
        }

    cluster_w_raw: dict[str, float] = defaultdict(float)
    cluster_correct: dict[str, bool] = {}
    for i in valid_idx:
        ans_s = str(norm_answers[i]).strip()
        can = canon_map.get(ans_s, ans_s)
        cluster_w_raw[can] += raw_w[i]
        cluster_correct[can] = cluster_correct.get(can, False) or bool(traces[i].get("correct"))

    ordered = sorted(cluster_w_raw.items(), key=lambda kv: kv[1], reverse=True)
    maj_ans, w1 = ordered[0]
    w2 = ordered[1][1] if len(ordered) > 1 else 0.0
    maj_corr = cluster_correct.get(maj_ans, False)

    naive_score = w1 / k_valid
    upper_margin = (w1 - w2) / k_total
    lower_margin = (w1 - w2 - m_trunc) / k_total
    care_delta = (w1 - w2 - lam * m_trunc) / k_total
    care_conf = max(0.0, min(1.0, 0.5 + 0.5 * care_delta))

    total_weight = sum(cluster_w_raw.values())
    probs = [w / total_weight for _, w in ordered if w > 0]
    ent = -sum(p * math.log(p) for p in probs)

    return {
        "majority_answer": maj_ans,
        "majority_correct": maj_corr,
        "naive_score": round(naive_score, 6),
        "upper_margin": round(upper_margin, 6),
        "lower_margin": round(lower_margin, 6),
        "care_delta": round(care_delta, 6),
        "care_conf": round(care_conf, 6),
        "entropy_valid": round(ent, 6),
        "m_trunc": m_trunc,
        "m_err": m_err,
        "k_valid": k_valid,
        "k_total": k_total,
    }


def _trace_weights_for_method(
    traces: list[dict[str, Any]],
    *,
    method: str,
    cisc_map: dict[tuple[str, int], float | None] | None = None,
    risc_map: dict[tuple[str, str], float] | None = None,
) -> list[float]:
    if method == "SC":
        return [1.0] * len(traces)

    if method == "CISC":
        raw = []
        for t in traces:
            vc = (cisc_map or {}).get((t["problem_id"], int(t["sample_idx"])))
            raw.append(vc / 100.0 if isinstance(vc, (int, float)) and not math.isnan(vc) else None)
        valid_vals = [v for v in raw if v is not None]
        if not valid_vals:
            return [1.0] * len(traces)
        mean_v = sum(valid_vals) / len(valid_vals)
        return [v if v is not None else mean_v for v in raw]

    if method in ("Self-RISC", "Cross-RISC"):
        norm_ans = [normalize_care_answer(t.get("extracted_answer")) for t in traces]
        canon_map = {}
        if any(ans and not trace.get("canonical_answer") for ans, trace in zip(norm_ans, traces, strict=True)):
            _, canon_map = _cluster_equivalent_answers(norm_ans)
        weights: list[float] = []
        for idx_t, t in enumerate(traces):
            ans = norm_ans[idx_t]
            if isinstance(ans, str) and ans.strip():
                can = str(t.get("canonical_answer") or canon_map.get(ans.strip(), ans.strip()))
                p_yes = (risc_map or {}).get((t["problem_id"], can), 0.5)
                weights.append(float(p_yes))
            else:
                weights.append(1.0)
        return weights

    raise ValueError(f"Unknown method: {method}")


def _precanonicalize_pools(traces_by_prob: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Attach problem-level canonical_answer once per trace so MC permutations avoid repeated SymPy calls."""
    out: dict[str, list[dict[str, Any]]] = {}
    for pid, pool in traces_by_prob.items():
        norm_ans = [normalize_care_answer(t.get("extracted_answer")) for t in pool]
        _, cmap = _cluster_equivalent_answers(norm_ans)
        new_pool: list[dict[str, Any]] = []
        for idx, t in enumerate(pool):
            a = norm_ans[idx]
            if isinstance(a, str) and a.strip():
                new_pool.append({**t, "canonical_answer": cmap.get(a.strip(), a.strip())})
            else:
                new_pool.append(dict(t))
        out[pid] = new_pool
    return out


def evaluate_calibration_mc(
    traces_by_prob: dict[str, list[dict[str, Any]]],
    *,
    method: str,
    k_sub: int,
    cisc_map: dict[tuple[str, int], float | None] | None = None,
    risc_map: dict[tuple[str, str], float] | None = None,
    n_perms: int = 50,
    lam: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Monte Carlo permutation evaluation comparing Naive vs +CARE calibration at fixed subsample size K."""
    rng = random.Random(seed)
    pre_pools = _precanonicalize_pools(traces_by_prob)
    pids = sorted(pre_pools.keys())
    naive_aurcs, care_aurcs = [], []
    naive_aurocs, care_aurocs = [], []
    naive_r80, care_r80 = [], []
    accs = []

    for _ in range(n_perms):
        items_n: list[TrustworthyItem] = []
        items_c: list[TrustworthyItem] = []
        confs_n, confs_c, errs = [], [], []
        n_corr = 0
        for pid in pids:
            pool = pre_pools[pid]
            sub = rng.sample(pool, min(k_sub, len(pool)))
            ws = _trace_weights_for_method(sub, method=method, cisc_map=cisc_map, risc_map=risc_map)
            cs = compute_care_score(sub, weights=ws, lam=lam)
            has_ans = cs["majority_answer"] is not None
            corr = bool(has_ans and cs["majority_correct"])
            if corr:
                n_corr += 1
            tot_tok = sum(int(t.get("total_tokens", 0)) for t in sub)
            gid = str(sub[0].get("question_group_id") or pid)
            items_n.append(TrustworthyItem(pid, gid, f"{method}", has_ans, corr, cs["naive_score"], tot_tok))
            items_c.append(TrustworthyItem(pid, gid, f"{method}+CARE", has_ans, corr, cs["care_conf"], tot_tok))
            confs_n.append(cs["naive_score"])
            confs_c.append(cs["care_conf"])
            errs.append(0 if corr else 1)

        cn = compute_risk_coverage_curve(items_n, coverage_grid=(0.80,))
        cc = compute_risk_coverage_curve(items_c, coverage_grid=(0.80,))
        naive_aurcs.append(float(cn["aurc"]))
        care_aurcs.append(float(cc["aurc"]))
        an = compute_auroc(confs_n, errs)
        ac = compute_auroc(confs_c, errs)
        if an is not None:
            naive_aurocs.append(an)
        if ac is not None:
            care_aurocs.append(ac)
        r80n = cn["grid"].get("0.80", {}).get("selective_risk")
        r80c = cc["grid"].get("0.80", {}).get("selective_risk")
        if r80n is not None:
            naive_r80.append(float(r80n))
        if r80c is not None:
            care_r80.append(float(r80c))
        accs.append(n_corr / max(1, len(pids)))

    mean_n = float(np.mean(naive_aurcs))
    mean_c = float(np.mean(care_aurcs))
    rel = 100.0 * (mean_n - mean_c) / mean_n if mean_n > 0 else 0.0
    return {
        "method": method,
        "k_sub": k_sub,
        "lam": lam,
        "n_problems": len(pids),
        "n_perms": n_perms,
        "accuracy": round(float(np.mean(accs)), 4),
        "naive_aurc": round(mean_n, 5),
        "care_aurc": round(mean_c, 5),
        "rel_aurc_reduction_pct": round(rel, 2),
        "naive_auroc": round(float(np.mean(naive_aurocs)), 4) if naive_aurocs else None,
        "care_auroc": round(float(np.mean(care_aurocs)), 4) if care_aurocs else None,
        "naive_risk_at_80": round(float(np.mean(naive_r80)), 4) if naive_r80 else None,
        "care_risk_at_80": round(float(np.mean(care_r80)), 4) if care_r80 else None,
    }
