"""1:1 reproduction of RISC (EMNLP 2026, mjdddol/agreement-is-not-truth): CBW + Verifier + LTT."""

from __future__ import annotations

import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

from ..evaluation.trustworthy import TrustworthyItem, compute_risk_coverage_curve
from .api_client import BaselineChatClient, UsageLedger
from .qwen_tir import _cluster_equivalent_answers

# Exact VERIFY_PROMPT from mjdddol/agreement-is-not-truth/code/scripts/08_run_api_verifier.py
RISC_VERIFY_PROMPT = """Read the following question and proposed answer carefully. Decide if the proposed answer is correct.

Question:
{question}

Proposed reasoning:
{reasoning}

Proposed final answer:
{answer}

Is the proposed final answer correct? Reply with exactly one word: "yes" or "no"."""


def parse_yes(text: str | None) -> bool | None:
    """Exact `parse_yes` from `08_run_api_verifier.py`."""
    if not text:
        return None
    t = text.strip().lower()
    m = re.match(r"\W*(yes|no)\b", t)
    if m:
        return m.group(1) == "yes"
    if "yes" in t and "no" not in t:
        return True
    if "no" in t and "yes" not in t:
        return False
    # Check final line if reasoning/text leaked and final line is unambiguously yes/no
    last = next((ln.strip() for ln in reversed(t.splitlines()) if ln.strip()), "")
    m2 = re.fullmatch(r"\W*(yes|no)\W*", last)
    if m2:
        return m2.group(1) == "yes"
    return None


def compute_agreement_features(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact agreement statistics (majority_answer, rho, margin, entropy, num_unique)."""
    raw_answers = [t.get("answer") for t in traces]
    _, canon_map = _cluster_equivalent_answers(raw_answers)

    valid_indices: list[int] = []
    valid_canon: list[str] = []
    n_truncated = 0
    for idx, t in enumerate(traces):
        if t.get("truncated"):
            n_truncated += 1
        a = t.get("answer")
        if isinstance(a, str) and a.strip():
            valid_indices.append(idx)
            valid_canon.append(canon_map.get(a.strip(), a.strip()))

    k_sampled = len(traces)
    k_valid = len(valid_canon)
    if k_valid == 0:
        return {
            "majority_answer": None,
            "representative_reasoning": "",
            "majority_ratio": 0.0,
            "margin": 0.0,
            "entropy": 0.0,
            "num_unique": 0,
            "k_valid": 0,
            "k_sampled": k_sampled,
            "n_truncated": n_truncated,
        }

    counts = Counter(valid_canon).most_common()
    maj_ans, c1 = counts[0]
    c2 = counts[1][1] if len(counts) > 1 else 0
    # Consistent with agreement-is-not-truth: ratio over k_valid (and over k_sampled recorded too)
    maj_ratio = c1 / k_valid
    margin = (c1 - c2) / k_valid
    probs = [cnt / k_valid for _, cnt in counts]
    entropy = -sum(p * math.log(p) for p in probs if p > 0)

    # Pick representative reasoning trace for majority_answer (prefer non-truncated longest valid trace)
    rep_reasoning = ""
    best_len = -1
    for idx in valid_indices:
        a = str(traces[idx].get("answer") or "").strip()
        if canon_map.get(a, a) == maj_ans:
            txt = str(traces[idx].get("text") or "")
            if len(txt) > best_len:
                best_len = len(txt)
                rep_reasoning = txt

    return {
        "majority_answer": maj_ans,
        "representative_reasoning": rep_reasoning,
        "majority_ratio": round(maj_ratio, 6),
        "majority_ratio_sampled": round(c1 / max(1, k_sampled), 6),
        "margin": round(margin, 6),
        "entropy": round(entropy, 6),
        "num_unique": len(counts),
        "k_valid": k_valid,
        "k_sampled": k_sampled,
        "n_truncated": n_truncated,
    }


def _run_verifier_calls(
    *,
    question: str,
    reasoning: str,
    answer: str,
    client: BaselineChatClient,
    k_v: int = 4,
    temperature: float = 0.5,
    max_tokens: int = 8192,
    label: str = "self",
    concurrency: int = 1,
) -> dict[str, Any]:
    prompt = RISC_VERIFY_PROMPT.format(
        question=question.strip(),
        reasoning=reasoning.strip()[:12000],
        answer=answer.strip(),
    )

    def _run_one(v_idx: int) -> tuple[int, UsageLedger, str]:
        sub_ledger = UsageLedger()
        sub_client = client.fork(ledger=sub_ledger)
        rep = sub_client.complete_messages(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort="low",
            action=f"risc_verify_{label}_v{v_idx + 1}",
        )
        return v_idx, sub_ledger, (rep.text or "").strip()

    if concurrency > 1 and k_v > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, k_v)) as ex:
            v_results = list(ex.map(_run_one, range(k_v)))
    else:
        v_results = [_run_one(v_idx) for v_idx in range(k_v)]
    v_results.sort(key=lambda item: item[0])

    yes_cnt = 0
    no_cnt = 0
    unparsed = 0
    raw_outputs: list[str] = []
    for _, sub_ledger, txt in v_results:
        client.ledger.input_tokens += sub_ledger.input_tokens
        client.ledger.output_tokens += sub_ledger.output_tokens
        client.ledger.reasoning_tokens += sub_ledger.reasoning_tokens
        client.ledger.total_tokens += sub_ledger.total_tokens
        client.ledger.api_calls += sub_ledger.api_calls
        client.ledger.wall_time_s += sub_ledger.wall_time_s
        raw_outputs.append(txt[:80])
        yn = parse_yes(txt)
        if yn is True:
            yes_cnt += 1
        elif yn is False:
            no_cnt += 1
        else:
            unparsed += 1

    valid_v = yes_cnt + no_cnt
    # Match agreement-is-not-truth: yes / K_v (and also record yes / valid_v)
    p_yes = round(yes_cnt / max(1, k_v), 6)
    client.emit({
        "event": f"risc_verifier_{label}",
        "yes_count": yes_cnt,
        "no_count": no_cnt,
        "unparsed": unparsed,
        "p_yes": p_yes,
        "valid_v": valid_v,
    })
    return {
        "yes_count": yes_cnt,
        "no_count": no_cnt,
        "unparsed": unparsed,
        "p_yes": p_yes,
        "p_yes_valid": round(yes_cnt / valid_v, 6) if valid_v > 0 else 0.5,
        "raw_outputs": raw_outputs,
        "verifier_tokens": client.ledger.total_tokens,
        "verifier_calls": client.ledger.api_calls,
    }


def run_risc_from_pool(
    problem: str,
    pool: dict[str, Any],
    self_client: BaselineChatClient,
    *,
    indep_client: BaselineChatClient | None = None,
    k_v: int = 4,
    temperature: float = 0.5,
    verifier_max_tokens: int = 8192,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Run 1:1 RISC (EMNLP 2026) feature extraction + K_v=4 verifier(s) on a CoT pool."""
    traces = list(pool.get("traces") or ())
    feats = compute_agreement_features(traces)
    maj_ans = feats["majority_answer"]
    rep_reasoning = feats["representative_reasoning"]
    pool_tokens = int(pool.get("pool_total_tokens") or 0)
    pool_calls = int(pool.get("pool_api_calls") or 0)

    if not maj_ans:
        return {
            "method": "RISC",
            "final_answer": None,
            "confidence": 0.0,
            "risc_self_score": 0.0,
            "risc_indep_score": 0.0,
            **{k: v for k, v in feats.items() if k != "representative_reasoning"},
            "self_verifier": None,
            "indep_verifier": None,
            "total_tokens": pool_tokens,
            "total_tokens_with_indep": pool_tokens,
            "api_calls": pool_calls,
            "wall_time_s": 0.0,
        }

    self_res = _run_verifier_calls(
        question=problem,
        reasoning=rep_reasoning,
        answer=maj_ans,
        client=self_client,
        k_v=k_v,
        temperature=temperature,
        max_tokens=verifier_max_tokens,
        label="self",
        concurrency=concurrency,
    )
    risc_self = round(0.5 * (feats["majority_ratio"] + self_res["p_yes"]), 6)

    indep_res: dict[str, Any] | None = None
    risc_indep: float | None = None
    if indep_client is not None:
        indep_res = _run_verifier_calls(
            question=problem,
            reasoning=rep_reasoning,
            answer=maj_ans,
            client=indep_client,
            k_v=k_v,
            temperature=temperature,
            max_tokens=verifier_max_tokens,
            label="indep",
            concurrency=concurrency,
        )
        risc_indep = round(0.5 * (feats["majority_ratio"] + indep_res["p_yes"]), 6)

    return {
        "method": "RISC",
        "final_answer": maj_ans,
        "confidence": risc_self,
        "risc_self_score": risc_self,
        "risc_indep_score": risc_indep,
        **{k: v for k, v in feats.items() if k != "representative_reasoning"},
        "self_verifier": self_res,
        "indep_verifier": indep_res,
        "aux_tokens": self_client.ledger.total_tokens,
        "indep_aux_tokens": indep_client.ledger.total_tokens if indep_client is not None else 0,
        "total_tokens": pool_tokens + self_client.ledger.total_tokens,
        "total_tokens_with_indep": pool_tokens + (indep_client.ledger.total_tokens if indep_client is not None else 0),
        "api_calls": pool_calls + self_client.ledger.api_calls,
        "wall_time_s": round(
            self_client.ledger.wall_time_s + (indep_client.ledger.wall_time_s if indep_client is not None else 0.0),
            3,
        ),
    }


def clopper_pearson_upper(k_wrong: int, n_accepted: int, *, conf: float = 0.95) -> float:
    """Exact Clopper-Pearson upper bound on P(error) from `fig4_target_alpha.py`."""
    if n_accepted == 0 or k_wrong >= n_accepted:
        return 1.0
    return float(beta_dist.ppf(conf, k_wrong + 1, n_accepted - k_wrong))


def calibrate_ltt_threshold(
    cal_rows: list[dict[str, Any]],
    score_key: str,
    alpha: float,
    *,
    conf: float = 0.95,
) -> float | None:
    """Learn-then-Test Bonferroni-corrected threshold calibration from `fig4_target_alpha.py`."""
    valid = [r for r in cal_rows if r.get(score_key) is not None]
    if not valid:
        return None
    scored = sorted(valid, key=lambda r: -float(r[score_key]))
    n_total = len(scored)
    per_ucb_conf = 1.0 - (1.0 - conf) / max(n_total, 1)
    n_wrong = 0
    best_thresh: float | None = None
    for idx, r in enumerate(scored):
        if not bool(r["correct"]):
            n_wrong += 1
        ucb = clopper_pearson_upper(n_wrong, idx + 1, conf=per_ucb_conf)
        if ucb <= alpha:
            best_thresh = float(r[score_key])
    return best_thresh


def _fit_balanced_logistic(X: np.ndarray, y: np.ndarray, *, l2_c: float = 1.0) -> tuple[np.ndarray, float] | None:
    """Fit L2-regularized class-balanced logistic regression via scipy BFGS (matches sklearn)."""
    n, d = X.shape
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    w_pos = n / (2.0 * n_pos)
    w_neg = n / (2.0 * n_neg)
    sample_w = np.where(y == 1, w_pos, w_neg)
    reg = 1.0 / max(1e-8, l2_c)

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        logits = np.clip(X @ w + b, -40.0, 40.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        loss = float(
            np.sum(sample_w * (np.logaddexp(0.0, logits) - y * logits))
            + 0.5 * reg * np.dot(w, w)
        )
        diff = sample_w * (probs - y)
        grad_w = X.T @ diff + reg * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(_loss_and_grad, np.zeros(d + 1), jac=True, method="BFGS", options={"maxiter": 500})
    return res.x[:d], float(res.x[d])


def _predict_logistic_pos(params: tuple[np.ndarray, float] | None, X: np.ndarray) -> np.ndarray:
    if params is None:
        return np.full(X.shape[0], 0.5)
    w, b = params
    logits = np.clip(X @ w + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logits))


def evaluate_risc_suite(
    rows: list[dict[str, Any]],
    *,
    verifier_key: str = "self_p_yes",
    alphas: tuple[float, ...] = (0.05, 0.10, 0.20),
    seeds: tuple[int, ...] = tuple(range(20)),
) -> dict[str, Any]:
    """Run full RISC evaluation (AURC/E-AURC + multi-seed 50/50 LR + LTT risk-control transfer)."""
    valid_rows = [r for r in rows if r.get("majority_answer") and r.get(verifier_key) is not None]
    if not valid_rows:
        return {"n": 0, "error": "no_valid_rows"}

    def _aurc_for_score(sub_rows: list[dict[str, Any]], key: str) -> dict[str, float]:
        items = [
            TrustworthyItem(
                problem_id=str(r["problem_id"]),
                question_group_id=str(r.get("question_group_id") or r["problem_id"]),
                condition=key,
                has_answer=True,
                correct=bool(r["correct"]),
                confidence=float(r[key]),
                total_tokens=int(r.get("total_tokens") or 0),
                abstained=False,
            )
            for r in sub_rows
        ]
        curve = compute_risk_coverage_curve(items)
        return {"aurc": float(curve["aurc"]), "e_aurc": float(curve["e_aurc"])}

    # Unsupervised / direct scores on full dataset
    enriched = []
    for r in valid_rows:
        p_y = float(r[verifier_key])
        mr = float(r["majority_ratio"])
        enriched.append({
            **r,
            "score_agreement": mr,
            "score_verifier": p_y,
            "score_risc_mean": 0.5 * (mr + p_y),
        })

    direct_curves = {
        "agreement_only": _aurc_for_score(enriched, "score_agreement"),
        "verifier_only": _aurc_for_score(enriched, "score_verifier"),
        "risc_mean": _aurc_for_score(enriched, "score_risc_mean"),
    }

    # 50/50 split LR + LTT calibration across seeds (exact 05_risc_full_pilot.py + fig4_target_alpha.py protocol)
    lr_feature_sets = {
        "lr_agreement": ["majority_ratio", "margin", "entropy", "num_unique"],
        "lr_verifier": [verifier_key],
        "lr_risc_full": ["majority_ratio", "margin", "entropy", "num_unique", verifier_key],
    }
    ltt_methods = ["score_agreement", "score_verifier", "score_risc_mean", *lr_feature_sets.keys()]
    ltt_stats: dict[str, dict[str, list[float]]] = {
        f"{m}@{a}": {"coverage": [], "selective_risk": [], "violated": []}
        for m in ltt_methods
        for a in alphas
    }
    lr_test_aurcs: dict[str, list[float]] = {m: [] for m in lr_feature_sets}

    for seed in seeds:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(enriched))
        half = len(enriched) // 2
        if half < 4 or len(enriched) - half < 4:
            continue
        cal = [dict(enriched[i]) for i in perm[:half]]
        test = [dict(enriched[i]) for i in perm[half:]]
        for m_name, fkeys in lr_feature_sets.items():
            X_cal = np.array([[float(r[k]) for k in fkeys] for r in cal])
            y_cal = np.array([int(not bool(r["correct"])) for r in cal])
            X_test = np.array([[float(r[k]) for k in fkeys] for r in test])
            model_params = _fit_balanced_logistic(X_cal, y_cal)
            p_cal = 1.0 - _predict_logistic_pos(model_params, X_cal)
            p_test = 1.0 - _predict_logistic_pos(model_params, X_test)
            for r, sc in zip(cal, p_cal):
                r[m_name] = float(sc)
            for r, sc in zip(test, p_test):
                r[m_name] = float(sc)
            lr_test_aurcs[m_name].append(_aurc_for_score(test, m_name)["aurc"])

        for m_name in ltt_methods:
            for alpha in alphas:
                tau = calibrate_ltt_threshold(cal, m_name, alpha)
                if tau is None:
                    cov, sel_risk, viol = 0.0, 0.0, 0.0
                else:
                    accepted = [r for r in test if float(r[m_name]) >= tau]
                    cov = len(accepted) / len(test)
                    sel_risk = (
                        sum(int(not bool(r["correct"])) for r in accepted) / len(accepted)
                        if accepted
                        else 0.0
                    )
                    viol = float(sel_risk > alpha and len(accepted) > 0)
                bucket = ltt_stats[f"{m_name}@{alpha}"]
                bucket["coverage"].append(cov)
                bucket["selective_risk"].append(sel_risk)
                bucket["violated"].append(viol)

    ltt_summary = {
        k: {
            "mean_coverage": round(float(np.mean(v["coverage"])), 4) if v["coverage"] else 0.0,
            "mean_selective_risk": round(float(np.mean(v["selective_risk"])), 4) if v["selective_risk"] else 0.0,
            "violation_rate": round(float(np.mean(v["violated"])), 4) if v["violated"] else 0.0,
        }
        for k, v in ltt_stats.items()
    }
    lr_mean_aurc = {
        m: round(float(np.mean(vals)), 4) if vals else None
        for m, vals in lr_test_aurcs.items()
    }
    cbw_count = sum(1 for r in enriched if float(r["majority_ratio"]) >= 0.5 and not bool(r["correct"]))
    return {
        "n": len(enriched),
        "cbw_count": cbw_count,
        "direct_curves": direct_curves,
        "lr_mean_test_aurc": lr_mean_aurc,
        "ltt_summary": ltt_summary,
    }
