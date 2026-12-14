"""Counterfactual stopping for a fixed weighted vote and a selective terminal rule."""

from __future__ import annotations

from collections import Counter

import numpy as np

from ricl_experiment.pact import ensure_canonical_answers
from ricl_experiment.pact.support import compute_tpcs_support


def prefix_decisions(masses: dict[str, float], remaining: int, cutoff: float) -> tuple[bool, str]:
    """Return winner stability and the selective action on the same prefix.

    Input is in first-appearance order, with frozen nonnegative scores. Each
    future vote may add up to one unit to a single cluster or abstain.
    Ties favor the earlier representative. The cutoff is in mass units.
    """
    if remaining < 1 or cutoff <= 0:
        raise ValueError("Expect a nonterminal prefix and positive cutoff")
    winner = max(masses, key=masses.get, default=None)
    best = masses.get(winner, 0.0)
    # A new cluster can receive every remaining vote but loses a tie.
    locked = winner is not None and best >= remaining
    earlier = True
    for key, weight in masses.items():
        if key == winner:
            earlier = False
        elif weight + remaining > best or (earlier and weight + remaining == best):
            locked = False
    if best + remaining < cutoff:
        return locked, "reject"
    if best >= cutoff and locked:
        return locked, "answer"
    return locked, "continue"


def exact_diagnostic(paths, score, tau, cache):
    """Audit 2/4/6/8 checkpoints. Only validation below sees future votes."""
    stops = Counter()
    full = vote = selective = recovered = delayed = answer_saving = 0
    threshold = 9 * tau
    n = 0
    for i, traces in enumerate(paths):
        n += 1
        weights = [score(t) for t in traces]
        if len(weights) != 8 or not all(0 <= w <= 1 for w in weights):
            raise ValueError("Expected eight bounded scores")
        vote_k = exact_k = 8
        vote_ans = exact_ans = None
        action = "terminal"
        prefix = []
        for k in (2, 4, 6):
            keys = ensure_canonical_answers(traces[:k])
            if keys[: len(prefix)] != prefix:
                raise AssertionError("Prefix representative changed")
            prefix = keys
            masses = {}
            for key, weight in zip(keys, weights[:k], strict=True):
                if key is not None:
                    masses[key] = masses.get(key, 0.0) + weight
            leader = max(masses, key=masses.get, default=None)
            locked, decision = prefix_decisions(masses, 8 - k, threshold)
            if vote_k == 8 and locked:
                vote_k, vote_ans = k, leader
            if exact_k == 8 and decision != "continue":
                exact_k, action = k, decision
                if action == "answer":
                    exact_ans = leader

        # Check the actual canonical strings, including rejection vs acceptance.
        result, support = compute_tpcs_support(traces, weights)
        winner = result["majority_answer"]
        if ensure_canonical_answers(traces)[:6] != prefix:
            raise AssertionError("Terminal clustering changed the prefix")
        if abs(support - cache["tpcs8"].flat[i]) > 1e-12:
            raise AssertionError("Replay order does not match the stored path")
        terminal = winner if support * (8 / 9) >= tau else None
        if vote_k < 8 and vote_ans != winner:
            raise AssertionError("Weighted vote changed after the lock")
        if exact_k < 8 and exact_ans != terminal:
            raise AssertionError("Terminal answer or abstention changed")
        if action == "answer":
            prefix_result, _ = compute_tpcs_support(traces[:exact_k], weights[:exact_k])
            if prefix_result["majority_correct"] != result["majority_correct"]:
                raise AssertionError("Grading changed for the same canonical answer")
        stops[action, exact_k] += 1
        budget = int(cache["tok8"].flat[i])
        v = int(cache[f"tok{vote_k}"].flat[i])
        s = int(cache[f"tok{exact_k}"].flat[i])
        full += budget
        vote += v
        selective += s
        recovered += max(0, v - s)
        delayed += max(0, s - v)
        if action == "answer":
            answer_saving += budget - s
    if n != np.size(cache["tok8"]) or vote - selective != recovered - delayed:
        raise AssertionError("Path count or cost identity failed")
    print(f"exact 2468 | {n} paths, zero decision mismatches | {dict(stops)}")
    print(
        f"mean_tok={selective / n:.1f} reject_saving%={100 * (full - selective - answer_saving) / full:.2f} "
        f"answer_saving%={100 * answer_saving / full:.2f} total_saving%={100 * (full - selective) / full:.2f} "
        f"vote_saving%={100 * (full - vote) / full:.2f} "
        f"recovered_pp={100 * recovered / full:.2f} delayed_pp={100 * delayed / full:.2f}"
    )
