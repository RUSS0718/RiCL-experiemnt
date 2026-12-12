"""Zero-leakage dataset splits for CARE calibration (Dev-60) and blind test suite (hard310)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ricl_experiment.motivation_v5.ms2_repair import load_ms2_splits

REPO_ROOT = Path(__file__).resolve().parents[3]
HARD310_DIR = REPO_ROOT / "data" / "track3-hard310"


@dataclass(frozen=True)
class CareProblem:
    """One math problem in the CARE benchmark splits."""

    problem_id: str
    question_group_id: str
    source: str
    difficulty_tag: str
    split: str
    problem: str
    reference_answer: str


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_care_splits() -> dict[str, list[CareProblem]]:
    """Load strictly disjoint calibration (`dev60`), blind test (`aime60`, `beyondaime100`, `omnimath150`), and `smoke6`."""
    raw_dev60, _ = load_ms2_splits()
    dev60 = [
        CareProblem(
            problem_id=p.problem_id,
            question_group_id=p.question_group_id,
            source=p.source,
            difficulty_tag=p.difficulty_tag,
            split="cal_dev60",
            problem=p.problem,
            reference_answer=p.reference_answer,
        )
        for p in raw_dev60
    ]

    p_rows = _load_jsonl(HARD310_DIR / "problems.jsonl")
    k_rows = _load_jsonl(HARD310_DIR / "answer_key.jsonl")
    key_map = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}

    aime60: list[CareProblem] = []
    beyondaime100: list[CareProblem] = []
    omnimath150: list[CareProblem] = []

    for row in p_rows:
        pid = str(row["problem_id"])
        src = str(row.get("source") or pid.split("__", 1)[0])
        diff = str(row.get("difficulty_tag") or src)
        gid = str(row.get("question_group_id") or pid)
        ref = str(row.get("reference_answer") or key_map[pid])
        if src in ("aime_2024", "aime_2025"):
            cp = CareProblem(pid, gid, src, diff, "test_aime60", str(row["problem"]), ref)
            aime60.append(cp)
        elif src == "beyondaime":
            cp = CareProblem(pid, gid, src, diff, "test_beyondaime100", str(row["problem"]), ref)
            beyondaime100.append(cp)
        else:
            cp = CareProblem(pid, gid, src, diff, "test_omnimath150", str(row["problem"]), ref)
            omnimath150.append(cp)

    cal_pids = {p.problem_id for p in dev60}
    cal_gids = {p.question_group_id for p in dev60}
    test_all = aime60 + beyondaime100 + omnimath150
    test_pids = {p.problem_id for p in test_all}
    test_gids = {p.question_group_id for p in test_all}
    assert len(cal_pids & test_pids) == 0, "Leakage: dev60 overlaps hard310 problem_ids"
    assert len(cal_gids & test_gids) == 0, "Leakage: dev60 overlaps hard310 question_group_ids"

    # Stratified 6-problem smoke: 2 AIME (1x2024 + 1x2025), 2 BeyondAIME, 2 Omni-MATH (diff_8.0 + diff_9.0)
    a24 = next(p for p in aime60 if p.source == "aime_2024")
    a25 = next(p for p in aime60 if p.source == "aime_2025")
    ba0, ba1 = beyondaime100[0], beyondaime100[1]
    om8 = next(p for p in omnimath150 if p.difficulty_tag == "diff_8.0")
    om9 = next(p for p in omnimath150 if p.difficulty_tag in ("diff_9.0", "diff_9.5"))
    smoke6 = [a24, a25, ba0, ba1, om8, om9]

    return {
        "dev60": dev60,
        "aime60": aime60,
        "beyondaime100": beyondaime100,
        "omnimath150": omnimath150,
        "hard310": test_all,
        "all370": dev60 + test_all,
        "smoke6": smoke6,
    }
