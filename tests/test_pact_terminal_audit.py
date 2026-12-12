"""The diagnostic must preserve both the terminal answer and abstention."""

from itertools import product

from scripts.pact_terminal_audit import prefix_decisions


def test_prefix_decisions_exhaustive():
    # Include zero-weight representatives, unseen rivals, and both priorities
    # in a tie. All-missing and all-perfect suffixes attain both extremes.
    possible_votes = (None, "a", "b", "new")
    for present in ((), ("a",), ("a", "b")):
        for values in product((0, 0.5, 1, 1.5, 2, 3), repeat=len(present)):
            masses = dict(zip(present, values, strict=True))
            for remaining in (1, 2, 3):
                outcomes = set()
                for suffix in product(possible_votes, repeat=remaining):
                    final = masses.copy()
                    for label in suffix:
                        if label is not None:
                            final[label] = final.get(label, 0) + 1
                    winner = max(final, key=final.get, default=None)
                    outcomes.add((winner, final.get(winner, 0)))
                winners = {answer for answer, _ in outcomes}
                for cutoff in (0.5, 1, 2, 2.5, 3, 3.5, 5):
                    locked, action = prefix_decisions(masses, remaining, cutoff)
                    assert locked == (len(winners) == 1)
                    decisions = {ans if mass >= cutoff else None for ans, mass in outcomes}
                    if decisions == {None}:
                        assert action == "reject"
                    elif len(decisions) == 1:
                        assert action == "answer"
                    else:
                        assert action == "continue"


def test_same_winner_can_need_more_votes_and_unsettled_winner_can_be_rejected():
    assert prefix_decisions({"A": 4}, 2, 5.7312) == (True, "continue")
    assert prefix_decisions({"A": 3, "B": 3}, 2, 5.7312) == (False, "reject")
    assert prefix_decisions({"A": 6}, 2, 5.7312) == (True, "answer")
