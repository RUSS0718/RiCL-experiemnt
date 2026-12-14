"""Unit tests for Stage 2 dataset canonicalizers, grading & disjoint guards."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import ensure_canonical_answers
from scripts.build_wp17_stage2_datasets import grade_task_answer, normalize_open_qa_slug


def test_open_qa_lemma1_canonical_clustering() -> None:
    c1, ok1 = grade_task_answer("open_qa", None, "Chief of Protocol", "Look at doc.\n\\boxed{The Chief of Protocol.}")
    c2, ok2 = grade_task_answer("open_qa", None, "Chief of Protocol", "Thus final answer: chief of protocol")
    c3, ok3 = grade_task_answer("open_qa", None, "Chief of Protocol", "\\boxed{Secretary of State}")
    assert ok1 and ok2 and (not ok3)
    assert c1 == c2 == normalize_open_qa_slug("Chief of Protocol")
    clustered = ensure_canonical_answers(
        [
            {"extracted_answer": c1, "is_length_truncated": False},
            {"extracted_answer": c2, "is_length_truncated": False},
            {"extracted_answer": c3, "is_length_truncated": False},
        ]
    )
    assert clustered[0] == clustered[1]
    assert clustered[0] != clustered[2]


def test_science_mcq_extraction_and_clustering() -> None:
    c1, ok1 = grade_task_answer("science_mcq", None, "G", "After analysis, \\boxed{g}.")
    c2, ok2 = grade_task_answer("science_mcq", None, "G", "Final Answer: (G)")
    c3, ok3 = grade_task_answer("science_mcq", None, "G", "\\boxed{B}")
    assert ok1 and ok2 and (not ok3)
    assert c1 == c2 == "G"
    assert c3 == "B"
