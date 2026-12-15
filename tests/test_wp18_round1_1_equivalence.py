"""Unit tests for dual-track mathematical equivalence (offline grading v2 & prefix-causal online clustering v2)."""

from __future__ import annotations

import pytest

from ricl_experiment.pact.math_equivalence import (
    are_online_answers_equivalent,
    compare_math_answers,
    offline_grade_math_answer,
    online_prefix_cluster_answers,
)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        # 0002: power on \ln
        (r"\frac{(\ln 2)^3}{3}", r"\frac{1}{3} \ln ^{3}(2)"),
        (r"\frac{\ln^3 2}{3}", r"\frac{1}{3} \ln ^{3}(2)"),
        (r"\frac{(\ln 2)^3}{3}", r"\frac{\ln^3 2}{3}"),
        # 0011: unordered set vs comma list
        (r"\{0,3,5,6\}", "0, 3, 5, 6"),
        (r"\{6, 5, 3, 0\}", "0, 3, 5, 6"),
        # 0016: function expression with universal domain qualifier
        (r"x^2+1 \text{for all }x\in\mathbb R", r"f(x) = x^2 + 1"),
        (r"x^2+1 \text{ for all }x\in\mathbb R", r"x^2 + 1"),
        # 0025: factored vs expanded radical sum
        (r"2(1+\sqrt{2}+\sqrt{3})", r"2+2\sqrt{2}+2\sqrt{3}"),
        # 0028: factored vs expanded polynomial & commutativity
        (r"2x^3-16x^2-32x+256", r"2(x + 4)(x - 4)(x - 8)"),
        (r"2x^3 - 16x^2 - 32x + 256", r"2(x-4)(x+4)(x-8)"),
        # 0030: zero function variants
        (r"0 \text{for all }x\in\mathbb R", r"f(x) = 0"),
        (r"f(x)\equiv 0\text{ for all }x\in\mathbb R", r"f(x) = 0"),
        (r"f(x) \equiv 0", r"f \equiv 0"),
        (r"0 \text{ for all } x \in \mathbb{R}", r"f(x)\equiv 0 \text{ for all } x\in\mathbb{R}"),
        # 0045: floor fraction formats
        (r"\lfloor\frac{n}{2}\rfloor+1", r"\lfloor n / 2\rfloor+1"),
        # 0055: verbose solution-set sentence vs equation
        (r"\text{For every }n\ge1,\text{ the set of real solutions is }\{4\}", r"\[ x = 4 \]"),
        (r"\{4\}", "4"),
        # 0063: named assignment spacing and order
        ("a=2,  b=-14", "a = 2, b = -14"),
        ("b = -14, a = 2", "a = 2, b = -14"),
        # 0073: polynomial whitespace
        ("(y - 2x)(y - 2x - 1)", "(y-2x)(y-2x-1)"),
        # Tuple assignments & unspaced thousands separators
        ("(3, 2)", r"\((p, q) = (3, 2)\)"),
        ("(2,1,2)", "(x, y, z) = (2, 1, 2)"),
        ("4002001", "4,002,001"),
    ],
)
def test_positive_equivalence_pairs(a: str, b: str) -> None:
    assert compare_math_answers(a, b) is True
    assert compare_math_answers(b, a) is True
    assert are_online_answers_equivalent(a, b) is True
    assert offline_grade_math_answer(a, b).status == "CORRECT"


@pytest.mark.parametrize(
    ("a", "b"),
    [
        # Unequal numeric/symbolic values
        ("6.875", r"\frac{55}{2}"),
        (r"\frac{3}{8}", r"\frac{5}{8}"),
        ("0, 3, 5, 8", "0, 3, 5, 6"),
        ("3, 6, 9, 12", "0, 3, 5, 6"),
        (r"2^{n-1} - 1", r"(n-2)2^n + 1"),
        (r"8\sqrt{5} + 16\sqrt{7}", r"16\sqrt{17} + 8\sqrt{5}"),
        # Ordered tuples MUST remain order-sensitive and distinct from sets
        ("(2, 4, 6)", "(6, 4, 2)"),
        ("(2, 4, 6)", r"\{2, 4, 6\}"),
        # Named assignments MUST respect variable names
        ("a = -14, b = 2", "a = 2, b = -14"),
        # Polynomial inequality
        ("2x^3 - 16x^2 - 32x + 255", "2(x + 4)(x - 4)(x - 8)"),
        # Adversarial branch-cut & sign counterexamples (must NEVER merge!)
        (r"\sqrt{x^2}", "x"),
        (r"\sqrt{x^2 + 2x + 1}", "x + 1"),
        (r"abs(x)", "x"),
        # Adversarial huge-integer & high-precision cancellation counterexamples
        (r"10^{20}", r"10^{20} + 1"),
        (r"10^{100}", r"10^{100} + 1"),
        (r"10^{20} + \pi", r"10^{20} + \pi + 1"),
        (r"1 + 10^{-25}", "1"),
    ],
)
def test_negative_non_equivalence_pairs(a: str, b: str) -> None:
    assert compare_math_answers(a, b) is False
    assert compare_math_answers(b, a) is False
    assert are_online_answers_equivalent(a, b) is False
    assert offline_grade_math_answer(a, b).status == "INCORRECT"


def test_discontinuous_symbolic_never_false_positive() -> None:
    # Subtle floor shift must NEVER be falsely merged as True
    res = compare_math_answers(r"\lfloor x \rfloor", r"\lfloor x + \frac{1}{1000} \rfloor")
    assert res is not True
    assert are_online_answers_equivalent(r"\lfloor x \rfloor", r"\lfloor x + \frac{1}{1000} \rfloor") is False


def test_huge_exponent_memory_guard() -> None:
    # Must never trigger MemoryError on huge/nested competition exponents
    assert compare_math_answers(r"2012^{2012}", r"2012^{2012}") is True
    assert compare_math_answers(r"10^{2997}", r"1000^{999}") is True
    res = compare_math_answers(r"2^{10000000}", r"3^{10000000}")
    assert res is not True


def test_ambiguous_and_unparseable_never_silently_false() -> None:
    # \log vs \ln must NOT be globally conflated, and must route to NEEDS_AUDIT offline
    assert compare_math_answers(r"\ln\frac{4}{3}", r"\log\frac{4}{3}") is None
    assert are_online_answers_equivalent(r"\ln\frac{4}{3}", r"\log\frac{4}{3}") is False
    res_log = offline_grade_math_answer(r"\ln\frac{4}{3}", r"\log\frac{4}{3}")
    assert res_log.status == "NEEDS_AUDIT"

    # Natural-language prose must route to NEEDS_AUDIT, never silent INCORRECT
    res_prose = offline_grade_math_answer(
        r"\text{\(f\) is unbounded above and below, so no maximum or minimum exists.}",
        r"2 \text{ and } 3750",
    )
    assert res_prose.status == "NEEDS_AUDIT"

    # Explicit audit override resolves audited problem cleanly
    overrides = {
        "wp18_r1_omni__0018": {
            "problem_status": "VALID",
            "candidate_verdicts": {r"\ln\frac{4}{3}": "CORRECT"},
        }
    }
    res_ov = offline_grade_math_answer(
        r"\ln\frac{4}{3}", r"\log\frac{4}{3}", problem_id="wp18_r1_omni__0018", audit_overrides=overrides
    )
    assert res_ov.status == "CORRECT"
    assert res_ov.audit_source == "manual_audit_v1"


def test_online_prefix_clustering_strict_prefix_invariance() -> None:
    sequences = [
        [r"\{0,3,5,6\}", "0, 3, 5, 6", "0, 3, 5, 8", r"\{6,5,3,0\}", "3, 6, 9, 12"],
        [r"x^2+1 \text{for all }x\in\mathbb R", "x^2 + 1", "x^2+1", r"x^2+1 \text{ for all }x\in\mathbb R", None],
        [r"0 \text{for all }x\in\mathbb R", r"f(x)\equiv 0", r"f \equiv 0", "0", "1"],
        [r"2x^3-16x^2-32x+256", r"2(x+4)(x-4)(x-8)", r"2(x-4)(x+4)(x-8)", "0"],
    ]
    for seq in sequences:
        full = online_prefix_cluster_answers(seq)
        for k in range(1, len(seq) + 1):
            assert online_prefix_cluster_answers(seq[:k]) == full[:k]
            # Appending arbitrary noisy suffix MUST NOT alter prefix clusters
            mutated = list(seq[:k]) + ["999999", r"f(x)=x^9", None, r"\{0,3,5,6\}"]
            assert online_prefix_cluster_answers(mutated)[:k] == full[:k]

    # Verify collapse to single cluster for verified synonym sequences
    c30 = online_prefix_cluster_answers(
        [
            r"0 \text{for all }x\in\mathbb R",
            r"f(x)\equiv 0\text{ for all }x\in\mathbb R",
            r"f(x) \equiv 0",
            r"f \equiv 0",
            r"0 \text{ for all } x \in \mathbb{R}",
        ]
    )
    assert len(set(c30)) == 1
