"""Replay the B3 v2 operating point on saved paths without fitting any threshold.

The optional Hard-201 development audit reproduces Tier A before changing the
cost accounting. Both diagnostics write to stdout only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ricl_experiment.pact import ensure_canonical_answers
from scripts.eval_pact_b1_blind260 import _load_new140_dataset
from scripts.eval_pact_p1_blind120 import _load_p1_dataset
from scripts.pact_terminal_audit import exact_diagnostic
from scripts.run_pact_ab_refinement_suite import _split_eval_setup
from scripts.run_pact_p0_frontier import (
    K_LEVELS,
    LTT_DELTA,
    _interpolate_isocost_ref,
    _monotone_upper_concave_hull,
)
from scripts.run_pact_stage0_redteam import _clopper_pearson_upper_cached
from scripts.run_pact_tierA_stress_suite import (
    ALPHAS_P0_STD,
    PRUNE_EPS,
    _build_base_permutations,
    _build_primary_specs,
    _build_verifier_cache,
    _calibrate_all_alphas_once,
    _candidate_thresholds,
    _clipped_score_fn,
    _eval_policy_batch,
    _extract_prefix_row_fast,
    _prepare_strategy_tensors,
)
from scripts.run_pact_upgrade_suite import (
    GATE0A_DIR,
    STAGE2_DIR,
    _group_by_cohort_pid,
    _load_jsonl,
)

PACT = "CertPACT_Tri248_m1.0"
FIXED = {f"RISC_TPCS_K{k}": k for k in K_LEVELS}
N_PERMS = 100
SEED = 42


def hard_cache(meta: Path, scores: Path) -> dict:
    groups = _group_by_cohort_pid(_load_jsonl(meta))
    first, second = groups["deepseek"], groups["qwen3_8"]
    pids = sorted(first.keys() & second.keys())
    if len(pids) != 201:
        raise ValueError("Expected the 201 paired development questions")
    weights = {r["trace_key"]: float(r["ep1_prob"]) for r in _load_jsonl(scores)}
    for pid in pids:
        for trace in first[pid] + second[pid]:
            retained = not trace.get("skip_prm") and not trace.get("is_length_truncated")
            if retained and not np.isfinite(weights.get(trace["trace_key"], np.nan)):
                raise ValueError("Missing or non-finite OOF score")
    data = {"pids": pids, "fam_a": first, "fam_b": second}
    base = _build_base_permutations(data, n_perms=N_PERMS, seed=SEED)
    return _build_verifier_cache(base, weights, include_veccisc=False)


def fixed_pruned_cost(cache, draw, pos, k, tau, accepted, *, m=0):
    """Terminal-only TPCS with safe rejection at PACT's intermediate checkpoints."""
    cost = np.broadcast_to(cache[f"tok{k}"][draw, pos], accepted.shape).copy()
    # Visit in reverse so the first feasible rejection determines the final bill.
    for j in (4, 2):
        if j >= k:
            continue
        upper = (j * cache[f"tpcs{j}"][draw, pos] + (k - j)) / (k + m)
        if np.any(cache[f"tpcs{k}"][draw, pos] * (k / (k + m)) > upper + PRUNE_EPS):
            raise AssertionError("Future TPCS exceeded prefix bound")
        stop = upper < tau[:, None] - PRUNE_EPS
        if np.any(stop & accepted):
            raise AssertionError("Pruning changed a fixed-K acceptance")
        cost = np.where(stop, cache[f"tok{j}"][draw, pos], cost)
    return cost


def stricter_coverage(policy, draw, cal, evaluation):
    """Charge the 40 original PACT candidates the Bonferroni price of 220."""
    grid = _candidate_thresholds(policy, draw, cal)
    accepted, correct, *_ = _eval_policy_batch(policy, draw, cal, grid)
    counts = accepted.sum(axis=1)
    errors = (accepted & ~correct).sum(axis=1)
    upper = np.array(
        [
            _clopper_pearson_upper_cached(int(e), int(n), round(LTT_DELTA / 220, 12))
            for e, n in zip(errors, counts)
        ]
    )
    thresholds = []
    for alpha in ALPHAS_P0_STD:
        valid = np.flatnonzero((counts > 0) & (upper <= alpha))
        thresholds.append(grid[valid[np.argmax(counts[valid])]] if len(valid) else 1.01)
    accepted, *_ = _eval_policy_batch(policy, draw, evaluation, np.array(thresholds))
    return accepted.mean(axis=1)


def replay(cache, spec, cal, evaluation):
    name = spec["name"]
    policy = _prepare_strategy_tensors(spec, cache)
    shape = (len(ALPHAS_P0_STD), len(evaluation))
    sums = {
        key: np.zeros(shape)
        for key in ("coverage", "v3_cost", "free_cost", "pruned_cost", "unpruned_cost")
    }
    certified = np.zeros(shape[0])
    strict = np.zeros(shape[0])
    for draw in range(N_PERMS):
        selected = _calibrate_all_alphas_once(policy, draw, cal, ALPHAS_P0_STD)
        tau = np.array([selected[alpha] for alpha in ALPHAS_P0_STD])
        active = tau <= policy["score_upper_bound"]
        accepted, _, cost, _, pruned, *_ = _eval_policy_batch(policy, draw, evaluation, tau)
        if np.any(accepted[~active]):
            raise AssertionError("A failed calibration accepted a question")
        certified += active
        if name in FIXED:
            pruned_cost = fixed_pruned_cost(cache, draw, evaluation, FIXED[name], tau, accepted)
            unpruned = cost
        else:
            pruned_cost = cost
            unpruned = np.where(pruned, cache["tok8"][draw, evaluation], cost)
            strict += stricter_coverage(policy, draw, cal, evaluation)
        sums["coverage"] += accepted
        sums["v3_cost"] += cost
        sums["free_cost"] += cost * active[:, None]
        sums["pruned_cost"] += pruned_cost * active[:, None]
        sums["unpruned_cost"] += unpruned * active[:, None]

    result = {key: val / N_PERMS for key, val in sums.items()}
    result["certified"] = certified / N_PERMS
    result["strict"] = strict / N_PERMS
    return result


def gaps(arms, weights, cost_key):
    """Pair by eval group and rebuild the reference frontier at each resampled cost."""
    values = {}
    for name, arm in arms.items():
        values[name] = (weights @ arm[cost_key].T, weights @ arm["coverage"].T)
    costs, coverage = values[PACT]
    deltas = np.empty_like(coverage)
    for row, col in np.ndindex(coverage.shape):
        points = [(name, values[name][0][row, col], values[name][1][row, col]) for name in FIXED]
        hull = _monotone_upper_concave_hull(points)
        ref = _interpolate_isocost_ref(costs[row, col], hull)[-1]
        deltas[row, col] = coverage[row, col] - ref
    return deltas * 100


def original_order(dataset):
    """Keep the archived sample indices and interleave generators."""
    rows = []
    gids = set()
    score = _clipped_score_fn(dataset["wmaps"]["p_adapt"])
    for pid in dataset["pids"]:
        first, second = dataset["fam_a"][pid], dataset["fam_b"][pid]
        traces = [t for pair in zip(first[:4], second[:4], strict=True) for t in pair]
        group = {t["question_group_id"] for t in traces}
        if len(traces) != 8 or len(group) != 1 or gids & group:
            raise ValueError("Expected distinct groups and complete eight-trace paths")
        gids.update(group)
        canons = {k: ensure_canonical_answers(traces[:k]) for k in K_LEVELS}
        row = _extract_prefix_row_fast(
            first[:4],
            second[:4],
            canons,
            score,
            has_lat=False,
            include_veccisc=False,
        )
        rows.append(row)
    return gids, {key: np.array([[r[key] for r in rows]]) for key in rows[0]}


def frozen_replay(label, cache, tau, n_groups):
    """Four counterfactuals on identical paths, holding the threshold fixed."""

    def run(name):
        spec = next(s for s in _build_primary_specs() if s["name"] == name)
        policy = _prepare_strategy_tensors(spec, cache)
        return _eval_policy_batch(policy, 0, slice(None), np.array([tau]))

    accepted, correct, combined, _, pruned, exit_k, _ = run(PACT)
    plain_acc, plain_corr, answer_only, *_ = run("CertPACT_248_m1.0")
    np.testing.assert_array_equal(accepted, plain_acc)
    np.testing.assert_array_equal(correct, plain_corr)
    terminal = cache["tok8"]
    # Same final decision as PACT at K=8. The raw, unshrunk cutoff is 9*tau/8.
    terminal_acc = cache["has8"] & (cache["tpcs8"] * (8 / 9) >= tau)
    terminal_corr = terminal_acc & cache["corr8"]
    reject_only = fixed_pruned_cost(cache, 0, slice(None), 8, np.array([tau]), terminal_acc, m=1)
    np.testing.assert_array_equal(
        terminal - combined, (terminal - answer_only) + (terminal - reject_only)
    )
    np.testing.assert_array_equal(terminal - reject_only, np.where(pruned, terminal - combined, 0))
    if np.any((answer_only < terminal) & (reject_only < terminal)):
        raise AssertionError("Early acceptance and terminal rejection overlapped")

    print(f"{label} | paths={terminal.size}, tau={tau}, m=1")
    print("policy accepted errors risk% mean_tok reduction_vs_full%")
    for name, acc, corr, cost in (
        ("terminal", terminal_acc, terminal_corr, terminal),
        ("reject-only", terminal_acc, terminal_corr, reject_only),
        ("answer-only", accepted, correct, answer_only),
        ("combined", accepted, correct, combined),
    ):
        n = int(acc.sum())
        errors = int((acc & ~corr).sum())
        risk = f"{100 * errors / n:.2f}" if n else "NA"
        print(
            f"{name} {n} {errors} {risk} {cost.mean():.1f} {100 * (1 - cost.sum() / terminal.sum()):.2f}"
        )
    extra = accepted & ~terminal_acc
    shared = accepted & terminal_acc
    if np.any(terminal_acc & ~accepted):
        raise AssertionError("Lost a terminal acceptance")
    print(
        f"early answers={int((accepted & (exit_k < 8)).sum())}, early rejections={int(pruned.sum())}, "
        f"extra answers={int(extra.sum())}, extra errors={int((extra & ~correct).sum())}, "
        f"shared correct->wrong={int((shared & terminal_corr & ~correct).sum())}, "
        f"shared wrong->correct={int((shared & ~terminal_corr & correct).sum())}"
    )
    affected = extra.reshape(-1, n_groups).any(axis=0)
    print(f"distinct groups with extra answers={int(affected.sum())}")

    # Match the checkpoints used by exact_diagnostic. The additional
    # adaptive test at six samples uses 7*tau rather than 9*tau.
    adaptive, graded, bill, *_ = run("CertPACT_Tri2468_m1.0")
    unpruned, labels, *_ = run("CertPACT_2468_m1.0")
    np.testing.assert_array_equal(adaptive, unpruned)
    np.testing.assert_array_equal(graded, labels)
    if np.any(terminal_acc & ~adaptive):
        raise AssertionError("Lost a terminal acceptance at 2468")
    added = adaptive & ~terminal_acc
    both = adaptive & terminal_acc
    print(
        f"adaptive 2468 | accepted={int(adaptive.sum())} errors={int((adaptive & ~graded).sum())} "
        f"saving%={100 * (1 - bill.sum() / terminal.sum()):.2f} "
        f"extra answers={int(added.sum())} extra errors={int((added & ~graded).sum())} "
        f"shared correct->wrong={int((both & terminal_corr & ~graded).sum())} "
        f"shared wrong->correct={int((both & ~terminal_corr & graded).sum())} "
        f"affected groups={int(added.reshape(-1, n_groups).any(axis=0).sum())}"
    )


def online_policy_diagnostic(permutations):
    report_path = ROOT / "results/pact_b3_v2_batch_throughput/pact_b3_v2_report.json"
    live = json.loads(report_path.read_text(encoding="utf-8"))
    if live["tau"] != 0.6368 or live["shrink_m"] != 1.0:
        raise ValueError("Expected the PR 80 B3 v2 operating point")
    seen = set()
    for label, data, expected in (
        ("P1", _load_p1_dataset(), 120),
        ("140-New", _load_new140_dataset(), 140),
    ):
        gids, original = original_order(data)
        if seen & gids or len(gids) != expected:
            raise AssertionError("Question group overlap or missing questions")
        seen.update(gids)
        frozen_replay(f"{label} original", original, live["tau"], len(gids))
        score = _clipped_score_fn(data["wmaps"]["p_adapt"])
        paths = (
            [
                t
                for pair in zip(data["fam_a"][p][:4], data["fam_b"][p][:4], strict=True)
                for t in pair
            ]
            for p in data["pids"]
        )
        exact_diagnostic(paths, score, live["tau"], original)
        if permutations:
            base = _build_base_permutations(data, n_perms=N_PERMS, seed=SEED)
            cache = _build_verifier_cache(base, data["wmaps"]["p_adapt"], include_veccisc=False)
            # The operating point is identical across all paths. Pool for
            # descriptive rates only, keeping the question count explicit.
            pooled = {k: v.reshape(1, -1) for k, v in cache.items() if isinstance(v, np.ndarray)}
            frozen_replay(
                f"{label} {expected} groups x {N_PERMS} orders", pooled, live["tau"], len(gids)
            )
            paths = (
                [t for pair in zip(a, b, strict=True) for t in pair]
                for first, second in zip(base["perms_a"], base["perms_b"], strict=True)
                for a, b in zip(first, second, strict=True)
            )
            exact_diagnostic(paths, score, live["tau"], pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--permutations", action="store_true", help="Check order sensitivity on the same questions"
    )
    parser.add_argument(
        "--hard201", action="store_true", help="Also run the Track 1 audit using local OOF inputs"
    )
    parser.add_argument("--meta", type=Path, default=GATE0A_DIR / "gate0a_meta.jsonl")
    parser.add_argument("--scores", type=Path, default=STAGE2_DIR / "stage2b_oof5_scores.jsonl")
    args = parser.parse_args()
    online_policy_diagnostic(args.permutations)
    if not args.hard201:
        return
    cache = hard_cache(args.meta, args.scores)
    cal, evaluation, weights, totals = _split_eval_setup(cache["gids"], n_boot=2000, seed=SEED)
    if len(cal) != 100 or len(evaluation) != 101 or len(set(cache["gids"])) != 201:
        raise ValueError("Expected the original Hard-201 split")
    arms = {}
    for spec in _build_primary_specs():
        if spec["name"] == PACT or spec["name"] in FIXED:
            arms[spec["name"]] = replay(cache, spec, cal, evaluation)
    original = ROOT / "results/pact_tierA_stress/pact_tierA_stress_report.json"
    reference = json.loads(original.read_text(encoding="utf-8"))["section1_primary_all9"][
        "Hard-201"
    ]["by_alpha"]
    point = np.full((1, len(evaluation)), 1 / len(evaluation))
    old = gaps(arms, point, "v3_cost")[0]
    free = gaps(arms, point, "free_cost")[0]
    matched = gaps(arms, np.vstack((point, weights / totals[:, None])), "pruned_cost")
    low, high = np.percentile(matched[1:], [2.5, 97.5], axis=0)
    pact = arms[PACT]
    print(
        "alpha cert% cov% cov@220% old_pp free_pp symmetric_pp [bootstrap 95%] unpruned_tok pruned_tok saving%"
    )
    for i, alpha in enumerate(ALPHAS_P0_STD):
        expected = reference[f"{alpha:.2f}"]
        for name, result in arms.items():
            stats = expected["strategies"][name]
            np.testing.assert_allclose(
                result["coverage"][i].mean(), stats["mean_coverage"], atol=5.1e-6
            )
            np.testing.assert_allclose(result["v3_cost"][i].mean(), stats["avg_tok"], atol=0.051)
        delta = expected["iso_comparisons"][PACT]["vs_risc_tpcs_hull"]["delta_coverage"]
        np.testing.assert_allclose(old[i], 100 * delta["diff_B_minus_A"], atol=0.002)
        full = pact["unpruned_cost"][i].mean()
        spent = pact["pruned_cost"][i].mean()
        saving = f"{100 * (1 - spent / full):.2f}" if full > 0 else "NA"
        print(
            f"{alpha:.2f} {100 * pact['certified'][i]:.0f} {100 * pact['coverage'][i].mean():.2f} "
            f"{100 * pact['strict'][i]:.2f} {old[i]:+.2f} {free[i]:+.2f} {matched[0, i]:+.2f} "
            f"[{low[i]:+.2f}, {high[i]:+.2f}] {full:.1f} {spent:.1f} {saving}"
        )


if __name__ == "__main__":
    main()
