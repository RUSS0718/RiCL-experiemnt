"""Trustworthy selection metrics, Risk-Coverage curves, LTT/RISC calibration, and paired Bootstrap CI."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import beta as beta_dist

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..track1 import evaluate_output, format_boxed_answer

DEFAULT_COVERAGE_GRID: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00)


@dataclass(frozen=True)
class TrustworthyItem:
    """Normalized per-problem observation used for selective risk and reliability evaluation."""

    problem_id: str
    question_group_id: str
    condition: str
    has_answer: bool
    correct: bool
    confidence: float
    total_tokens: int
    abstained: bool = False
    l1_tier: str = "UNCHECKABLE"
    cf_outcome: str = "not_triggered"


def infer_record_confidence(rec: Mapping[str, Any]) -> float:
    """Read native v0.3 confidence or derive monotone proxy confidence on archived Track 2 runs."""
    raw_conf = rec.get("confidence")
    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
        return float(max(0.0, min(1.0, float(raw_conf))))
    final_ans = rec.get("final_answer")
    if not isinstance(final_ans, str) or not final_ans.strip():
        return 0.0
    status = rec.get("status")
    stop_reason = rec.get("stop_reason")
    actions = list(rec.get("action_sequence") or rec.get("actions") or [])
    conf = 0.56
    if stop_reason == "consensus_passed":
        conf = 0.90
    elif stop_reason == "review_passed":
        repairs = sum(1 for a in actions if "repair" in str(a))
        switches = sum(1 for a in actions if "switch" in str(a))
        conf = max(0.62, 0.84 - 0.05 * repairs - 0.04 * switches)
    elif status != "completed":
        conf = 0.45
    return round(max(0.05, min(0.99, conf)), 4)


def build_trustworthy_items(
    records: Sequence[Mapping[str, Any]],
    answer_key: Mapping[str, Mapping[str, Any]],
    *,
    condition_filter: str | None = None,
) -> list[TrustworthyItem]:
    """Normalize Track 1/2/3 JSONL records with separated answer key and group IDs."""
    items: list[TrustworthyItem] = []
    for rec in records:
        cond = str(rec.get("condition") or "").strip()
        if condition_filter and cond != condition_filter:
            continue
        pid = str(rec.get("problem_id") or "").strip()
        ak = answer_key.get(pid)
        if not pid or ak is None:
            continue
        qgid = str(ak.get("question_group_id") or rec.get("question_group_id") or pid)
        ans = rec.get("final_answer")
        has_answer = isinstance(ans, str) and bool(ans.strip())
        if rec.get("outcome_bucket") in ("math_correct", "math_wrong"):
            correct = rec["outcome_bucket"] == "math_correct"
        elif has_answer:
            ev = evaluate_output(format_boxed_answer(ans), str(ak["reference_answer"]))
            correct = ev["status"] == "correct"
        else:
            correct = False
        conf = infer_record_confidence(rec)
        abstained = rec.get("decision") == "abstained" or not has_answer
        raw_tok = rec.get("known_total_tokens")
        if not isinstance(raw_tok, int) or raw_tok <= 0:
            cand_tok = rec.get("total_tokens")
            raw_tok = cand_tok if isinstance(cand_tok, int) else (raw_tok if isinstance(raw_tok, int) else 0)
        tokens = int(raw_tok)
        cf = rec.get("cf_summary") if isinstance(rec.get("cf_summary"), Mapping) else {}
        items.append(
            TrustworthyItem(
                problem_id=pid,
                question_group_id=qgid,
                condition=cond,
                has_answer=has_answer,
                correct=correct,
                confidence=conf,
                total_tokens=tokens,
                abstained=abstained,
                cf_outcome=str(cf.get("outcome") or "not_triggered"),
            )
        )
    return items


def compute_selective_metrics(
    items: Sequence[TrustworthyItem],
    *,
    threshold: float | None = None,
) -> dict[str, float | int]:
    """Compute exact METHOD_ALIGNMENT_v0.3 Section 6.2 selective reliability metrics."""
    total = len(items)
    if total == 0:
        return {
            "total": 0,
            "accepted": 0,
            "answered": 0,
            "correct_accepted": 0,
            "wrong_accepted": 0,
            "coverage": 0.0,
            "selective_risk": 0.0,
            "selective_accuracy": 1.0,
            "silent_error_rate": 0.0,
            "false_rejection_rate": 0.0,
            "end_to_end_accuracy": 0.0,
        }

    def _accepted(it: TrustworthyItem) -> bool:
        if not it.has_answer:
            return False
        if threshold is None:
            return not it.abstained
        return it.confidence >= threshold

    accepted_items = [it for it in items if _accepted(it)]
    answered_items = [it for it in items if it.has_answer]
    correct_all = sum(1 for it in items if it.has_answer and it.correct)
    accepted = len(accepted_items)
    correct_acc = sum(1 for it in accepted_items if it.correct)
    wrong_acc = accepted - correct_acc
    false_rej = sum(1 for it in answered_items if it.correct and not _accepted(it))

    return {
        "total": total,
        "accepted": accepted,
        "answered": len(answered_items),
        "correct_accepted": correct_acc,
        "wrong_accepted": wrong_acc,
        "coverage": round(accepted / total, 6),
        "selective_risk": round((wrong_acc / accepted) if accepted > 0 else 0.0, 6),
        "selective_accuracy": round((correct_acc / accepted) if accepted > 0 else 1.0, 6),
        "silent_error_rate": round(wrong_acc / total, 6),
        "false_rejection_rate": round((false_rej / correct_all) if correct_all > 0 else 0.0, 6),
        "end_to_end_accuracy": round(correct_all / total, 6),
    }


def _aurc_from_sorted_errors(errors: Sequence[float]) -> float:
    """Compute discrete Geifman & El-Yaniv AURC over N sorted samples (0=correct, 1=error)."""
    n = len(errors)
    if n == 0:
        return 0.0
    cum_err = 0.0
    risks: list[float] = []
    for idx, err in enumerate(errors, start=1):
        cum_err += float(err)
        risks.append(cum_err / idx)
    return sum(risks) / n


def compute_risk_coverage_curve(
    items: Sequence[TrustworthyItem],
    *,
    coverage_grid: Sequence[float] = DEFAULT_COVERAGE_GRID,
) -> dict[str, Any]:
    """Compute full Risk-Coverage curve, AURC, Oracle AURC, E-AURC, and matched-coverage grid."""
    if not items:
        return {
            "total": 0,
            "aurc": 0.0,
            "oracle_aurc": 0.0,
            "e_aurc": 0.0,
            "max_coverage": 0.0,
            "points": [],
            "grid": {},
        }

    tie_groups: dict[tuple[bool, float], list[float]] = defaultdict(list)
    for it in items:
        err = 0.0 if (it.has_answer and it.correct) else 1.0
        tie_groups[(it.has_answer, float(it.confidence))].append(err)
    sorted_errors: list[float] = []
    for key in sorted(tie_groups.keys(), reverse=True):
        grp = tie_groups[key]
        mean_err = sum(grp) / len(grp)
        sorted_errors.extend([mean_err] * len(grp))
    oracle_errors = sorted(0.0 if (it.has_answer and it.correct) else 1.0 for it in items)
    aurc = _aurc_from_sorted_errors(sorted_errors)
    oracle_aurc = _aurc_from_sorted_errors(oracle_errors)
    e_aurc = max(0.0, aurc - oracle_aurc)

    thresholds = sorted({it.confidence for it in items if it.has_answer}, reverse=True)
    points: list[dict[str, Any]] = []
    for thr in thresholds:
        m = compute_selective_metrics(items, threshold=thr)
        points.append({"threshold": thr, **m})
    full_m = compute_selective_metrics(items, threshold=0.0)
    if not points or points[-1]["coverage"] < full_m["coverage"]:
        points.append({"threshold": 0.0, **full_m})

    covs = [float(p["coverage"]) for p in points]
    risks = [float(p["selective_risk"]) for p in points]
    silents = [float(p["silent_error_rate"]) for p in points]
    max_cov = max(covs) if covs else 0.0
    grid: dict[str, dict[str, float | None]] = {}
    for target_c in coverage_grid:
        if target_c > max_cov + 1e-9 or not covs:
            grid[f"{target_c:.2f}"] = {"selective_risk": None, "silent_error_rate": None}
        else:
            r_val = float(np.interp(target_c, covs, risks))
            s_val = float(np.interp(target_c, covs, silents))
            grid[f"{target_c:.2f}"] = {
                "selective_risk": round(r_val, 6),
                "silent_error_rate": round(s_val, 6),
            }

    return {
        "total": len(items),
        "max_coverage": round(max_cov, 6),
        "aurc": round(aurc, 6),
        "oracle_aurc": round(oracle_aurc, 6),
        "e_aurc": round(e_aurc, 6),
        "full_coverage_metrics": full_m,
        "points": points,
        "grid": grid,
    }


def _clopper_pearson_upper(errors: int, accepted: int, alpha: float) -> float:
    if accepted <= 0 or errors >= accepted:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, errors + 1, accepted - errors))


def calibrate_ltt_threshold(
    cal_items: Sequence[TrustworthyItem],
    target_risk: float,
    *,
    delta: float = 0.10,
    max_grid_points: int = 20,
) -> dict[str, Any]:
    """Select the lowest confidence threshold whose Clopper-Pearson upper risk bound <= target_risk."""
    candidates = sorted({round(it.confidence, 4) for it in cal_items if it.has_answer})
    if not candidates:
        return {"threshold": 1.0, "cal_coverage": 0.0, "cal_ucb": 1.0, "valid_grid_size": 0}
    if max_grid_points > 0 and len(candidates) > max_grid_points:
        qs = np.quantile(candidates, np.linspace(0.0, 1.0, max_grid_points))
        candidates = sorted({round(float(q), 4) for q in qs})
    alpha_per_test = max(1e-6, delta / len(candidates))
    best: dict[str, Any] | None = None
    for thr in candidates:
        m = compute_selective_metrics(cal_items, threshold=thr)
        accepted = int(m["accepted"])
        errors = int(m["wrong_accepted"])
        if accepted == 0:
            continue
        ucb = _clopper_pearson_upper(errors, accepted, alpha_per_test)
        if ucb <= target_risk:
            best = {
                "threshold": thr,
                "cal_coverage": m["coverage"],
                "cal_risk": m["selective_risk"],
                "cal_ucb": round(ucb, 6),
                "valid_grid_size": len(candidates),
            }
            break
    if best is None:
        return {
            "threshold": 1.01,
            "cal_coverage": 0.0,
            "cal_risk": 0.0,
            "cal_ucb": 1.0,
            "valid_grid_size": len(candidates),
        }
    return best


def evaluate_calibrated_selective(
    items: Sequence[TrustworthyItem],
    *,
    target_risks: Sequence[float] = (0.05, 0.10, 0.15),
    delta: float = 0.10,
) -> dict[str, Any]:
    """Run group-isolated 50/50 calibration-eval split (no leakage across question_group_id)."""
    groups: dict[str, list[TrustworthyItem]] = defaultdict(list)
    for it in items:
        groups[it.question_group_id].append(it)
    ordered_groups = sorted(
        groups.keys(),
        key=lambda g: hashlib.sha256(g.encode("utf-8")).hexdigest(),
    )
    mid = max(1, len(ordered_groups) // 2)
    cal_items = [it for g in ordered_groups[:mid] for it in groups[g]]
    eval_items = [it for g in ordered_groups[mid:] for it in groups[g]] or cal_items

    results: list[dict[str, Any]] = []
    for tr in target_risks:
        cal = calibrate_ltt_threshold(cal_items, tr, delta=delta)
        ev_m = compute_selective_metrics(eval_items, threshold=float(cal["threshold"]))
        results.append({
            "target_risk": tr,
            "delta": delta,
            "calibrated_threshold": cal["threshold"],
            "cal_coverage": cal["cal_coverage"],
            "cal_ucb": cal.get("cal_ucb"),
            "eval_metrics": ev_m,
        })
    return {
        "n_groups_cal": len(ordered_groups[:mid]),
        "n_groups_eval": len(ordered_groups[mid:]) if ordered_groups[mid:] else len(ordered_groups[:mid]),
        "n_cal": len(cal_items),
        "n_eval": len(eval_items),
        "targets": results,
    }


def paired_group_bootstrap_ci(
    items_a: Sequence[TrustworthyItem],
    items_b: Sequence[TrustworthyItem],
    metric_fn: Callable[[Sequence[TrustworthyItem]], float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute paired cluster bootstrap 95% CI (metric(A) - metric(B)) over question_group_id."""
    by_pid_a = {it.problem_id: it for it in items_a}
    by_pid_b = {it.problem_id: it for it in items_b}
    shared_pids = sorted(set(by_pid_a) & set(by_pid_b))
    groups_a: dict[str, list[TrustworthyItem]] = defaultdict(list)
    groups_b: dict[str, list[TrustworthyItem]] = defaultdict(list)
    for pid in shared_pids:
        ia, ib = by_pid_a[pid], by_pid_b[pid]
        groups_a[ia.question_group_id].append(ia)
        groups_b[ia.question_group_id].append(ib)
    group_ids = sorted(groups_a)
    if not group_ids:
        return {"n_shared": 0, "n_groups": 0, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    obs_a = [it for g in group_ids for it in groups_a[g]]
    obs_b = [it for g in group_ids for it in groups_b[g]]
    obs_diff = float(metric_fn(obs_a) - metric_fn(obs_b))

    rng = random.Random(seed)
    diffs: list[float] = []
    n_g = len(group_ids)
    for _ in range(n_boot):
        drawn = rng.choices(group_ids, k=n_g)
        sa = [it for g in drawn for it in groups_a[g]]
        sb = [it for g in drawn for it in groups_b[g]]
        diffs.append(float(metric_fn(sa) - metric_fn(sb)))
    arr = np.sort(np.asarray(diffs, dtype=float))
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    return {
        "n_shared": len(shared_pids),
        "n_groups": n_g,
        "diff": round(obs_diff, 6),
        "ci_low": round(float(np.percentile(arr, 2.5)), 6),
        "ci_high": round(float(np.percentile(arr, 97.5)), 6),
        "p_value": round(min(1.0, 2.0 * min(p_le, p_ge)), 6),
    }


def plot_risk_coverage(curves_by_condition: Mapping[str, Mapping[str, Any]], out_png: Path) -> Path:
    """Plot side-by-side Risk-Coverage and Silent-Error-Coverage curves."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    for cond, curve in curves_by_condition.items():
        pts = curve.get("points") or []
        if not pts:
            continue
        xs = [float(p["coverage"]) for p in pts]
        ys_risk = [float(p["selective_risk"]) for p in pts]
        ys_silent = [float(p["silent_error_rate"]) for p in pts]
        aurc = float(curve.get("aurc") or 0.0)
        ax1.plot(xs, ys_risk, marker="o", markersize=3, linewidth=1.8, label=f"{cond} (AURC={aurc:.3f})")
        ax2.plot(xs, ys_silent, marker="o", markersize=3, linewidth=1.8, label=cond)
    for ax, title, ylabel in (
        (ax1, "Risk–Coverage Curve", "Selective Risk (Lower is Better)"),
        (ax2, "Silent Error Rate vs. Coverage", "Silent Error Rate (Wrong Accepted / Total)"),
    ):
        ax.set_xlabel("Coverage (Accepted / Total)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(-0.01, max(0.05, ax.get_ylim()[1]))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def evaluate_trustworthy_report(
    records: Sequence[Mapping[str, Any]],
    answer_key_path: Path,
    output_dir: Path,
    *,
    target_risks: Sequence[float] = (0.05, 0.10, 0.15),
    delta: float = 0.10,
) -> dict[str, Any]:
    """Generate offline Risk-Coverage, Silent Error, LTT/RISC calibration, and PNG plots."""
    ak: dict[str, dict[str, Any]] = {}
    for ln in answer_key_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            ak[str(row["problem_id"])] = row
    all_items = build_trustworthy_items(records, ak)
    conditions = sorted({it.condition for it in all_items})

    by_cond: dict[str, Any] = {}
    curves_for_plot: dict[str, Any] = {}
    for cond in conditions:
        sub = [it for it in all_items if it.condition == cond]
        curve = compute_risk_coverage_curve(sub)
        ltt = evaluate_calibrated_selective(sub, target_risks=target_risks, delta=delta)
        curves_for_plot[cond] = curve
        by_cond[cond] = {
            "n_items": len(sub),
            "full_metrics": compute_selective_metrics(sub, threshold=None),
            "aurc": curve["aurc"],
            "oracle_aurc": curve["oracle_aurc"],
            "e_aurc": curve["e_aurc"],
            "max_coverage": curve["max_coverage"],
            "grid": curve["grid"],
            "ltt_calibrated": ltt,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = plot_risk_coverage(curves_for_plot, output_dir / "risk_coverage.png")
    report = {
        "schema_version": "trustworthy-v0.3",
        "answer_key_size": len(ak),
        "conditions": conditions,
        "by_condition": by_cond,
        "risk_coverage_png": str(png_path),
    }
    report_path = output_dir / "trustworthy_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def evaluate_risc(
    b1sc_records: Sequence[Mapping[str, Any]],
    answer_key_path: Path,
    *,
    target_risks: Sequence[float] = (0.05, 0.10, 0.15),
    delta: float = 0.10,
) -> dict[str, Any]:
    """Evaluate RISC (Risk-Controlled Self-Consistency via LTT Clopper-Pearson calibration)."""
    ak = {
        str(row["problem_id"]): row
        for ln in answer_key_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for row in (json.loads(ln),)
    }
    risc_records = []
    for rec in b1sc_records:
        copy = dict(rec)
        copy["condition"] = "RISC"
        if "confidence" not in copy:
            copy["confidence"] = float(rec.get("vote_confidence") or infer_record_confidence(rec))
        risc_records.append(copy)
    items = build_trustworthy_items(risc_records, ak)
    return {
        "condition": "RISC",
        "curve": compute_risk_coverage_curve(items),
        "ltt": evaluate_calibrated_selective(items, target_risks=target_risks, delta=delta),
    }
