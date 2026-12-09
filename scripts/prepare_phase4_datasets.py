"""Prepare Phase 4 (#60) benchmark datasets:
1) glm_frozen200 (N=200): points read-only to results/track2-frozen200/dataset (reuses DeepSeek traces + PRM scores).
2) fresh2025 (N=60): AIME 2025 (30 local parquet) + HMMT Feb 2025 (30 MathArena public).
3) gpqa_diamond (N=198): GPQA-Diamond non-gated public multiple-choice A/B/C/D.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

AIME2025_PARQUET = Path(r"D:\project\RiCL_experiment\data\track1-sources\aime2025.parquet")
PHASE4_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase4")


def _fetch_all_rows(dataset: str, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config=default&split={split}&offset={offset}&length=100"
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = [x["row"] for x in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 100:
            break
        offset += len(batch)
    return rows


def build_fresh2025() -> None:
    out_dir = PHASE4_DIR / "fresh2025" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    p_rows: list[dict[str, Any]] = []
    k_rows: list[dict[str, Any]] = []

    # 1) AIME 2025 (30 problems)
    aime = pq.read_table(AIME2025_PARQUET).to_pylist()
    assert len(aime) == 30, f"Expected 30 AIME2025 problems, got {len(aime)}"
    for idx, row in enumerate(aime):
        raw_id = str(row.get("id", idx))
        pid = f"aime2025__{raw_id}"
        gid = f"aime_2025:{raw_id}"
        p_rows.append(
            {
                "problem_id": pid,
                "question_group_id": gid,
                "source": "aime_2025",
                "difficulty_tag": "aime_2025",
                "problem": str(row["problem"]).strip(),
            }
        )
        k_rows.append({"problem_id": pid, "question_group_id": gid, "reference_answer": str(row["answer"]).strip()})

    # 2) HMMT Feb 2025 (30 problems)
    hmmt = _fetch_all_rows("MathArena/hmmt_feb_2025", "train")
    assert len(hmmt) == 30, f"Expected 30 HMMT2025 problems, got {len(hmmt)}"
    for row in hmmt:
        pidx = str(row["problem_idx"])
        pid = f"hmmt2025__{pidx}"
        gid = f"hmmt_feb_2025:{pidx}"
        ptypes = row.get("problem_type") or []
        diff = ptypes[0] if isinstance(ptypes, list) and ptypes else "hmmt_2025"
        p_rows.append(
            {
                "problem_id": pid,
                "question_group_id": gid,
                "source": "hmmt_2025",
                "difficulty_tag": str(diff),
                "problem": str(row["problem"]).strip(),
            }
        )
        k_rows.append({"problem_id": pid, "question_group_id": gid, "reference_answer": str(row["answer"]).strip()})

    (out_dir / "problems.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in p_rows) + "\n", encoding="utf-8")
    (out_dir / "answer_key.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in k_rows) + "\n", encoding="utf-8")
    print(f"[fresh2025] wrote {len(p_rows)} problems (30 AIME2025 + {len(hmmt)} HMMT2025) to {out_dir}")


def build_gpqa_diamond() -> None:
    out_dir = PHASE4_DIR / "gpqa_diamond" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _fetch_all_rows("fingertap/GPQA-Diamond", "test")
    assert len(rows) == 198, f"Expected 198 GPQA-Diamond problems, got {len(rows)}"

    p_rows: list[dict[str, Any]] = []
    k_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        pid = f"gpqa_diamond__{idx:03d}"
        gid = f"gpqa_diamond:{idx:03d}"
        ans = str(row["answer"]).strip().upper()
        assert ans in {"A", "B", "C", "D"}, f"Unexpected GPQA answer {ans} at idx={idx}"
        q = (
            str(row["question"]).strip()
            + "\n\nNote: This is a multiple-choice science question with options A, B, C, and D. "
            + "Reason carefully step by step and put ONLY the single capital choice letter (A, B, C, or D) in \\boxed{}."
        )
        p_rows.append(
            {
                "problem_id": pid,
                "question_group_id": gid,
                "source": "gpqa_diamond",
                "difficulty_tag": "gpqa_diamond",
                "problem": q,
            }
        )
        k_rows.append({"problem_id": pid, "question_group_id": gid, "reference_answer": ans})

    (out_dir / "problems.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in p_rows) + "\n", encoding="utf-8")
    (out_dir / "answer_key.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in k_rows) + "\n", encoding="utf-8")
    print(f"[gpqa_diamond] wrote {len(p_rows)} problems to {out_dir}")


def main() -> None:
    build_fresh2025()
    build_gpqa_diamond()


if __name__ == "__main__":
    main()
