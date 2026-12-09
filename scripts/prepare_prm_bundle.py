"""Prepare gzipped PRM scoring bundles and ground-truth metadata from collected trace pools."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.motivation_v5.grading import is_answer_correct


def clean_steps(txt: str) -> list[str]:
    """Segment reasoning text cleanly for PRM scoring (matches prepare_autodl_inputs.py)."""
    clean = str(txt or "").strip()
    if len(clean) > 24000:
        clean = clean[:6000] + "\n\n" + clean[-18000:]
    raw = [c.strip() for c in clean.split("\n\n") if c.strip()]
    if len(raw) <= 1:
        raw = [c.strip() for c in clean.split("\n") if c.strip()]
    merged: list[str] = []
    for c in raw:
        if merged and len(c) < 30:
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)
    if len(merged) > 40:
        k = len(merged)
        step = k / 40.0
        merged = ["\n".join(merged[int(i * step) : int((i + 1) * step)]) for i in range(40)]
        merged = [m for m in merged if m.strip()]
    return merged


def load_problems_map(problems_path: Path, answer_key_path: Path) -> dict[str, CareProblem]:
    with problems_path.open("r", encoding="utf-8") as fh:
        p_rows = [json.loads(line) for line in fh if line.strip()]
    with answer_key_path.open("r", encoding="utf-8") as fh:
        k_rows = [json.loads(line) for line in fh if line.strip()]
    key_map = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
    out: dict[str, CareProblem] = {}
    for row in p_rows:
        pid = str(row["problem_id"])
        out[pid] = CareProblem(
            problem_id=pid,
            question_group_id=str(row["question_group_id"]),
            source=str(row["source"]),
            difficulty_tag=str(row.get("difficulty_tag") or row["source"]),
            split="eval",
            problem=str(row["problem"]),
            reference_answer=str(row.get("reference_answer") or key_map[pid]),
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle collected traces into PRM inputs + meta.")
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--answer-key", type=Path, required=True)
    parser.add_argument(
        "--pool",
        action="append",
        required=True,
        help="Spec as cohort_name=path/to/traces.jsonl (can pass multiple times)",
    )
    parser.add_argument("--max-k", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="bundle")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prob_by_id = load_problems_map(args.problems, args.answer_key)

    all_meta: list[dict[str, Any]] = []
    all_probs: dict[str, str] = {}
    all_items: list[list[Any]] = []

    for spec in args.pool:
        cohort, path_str = spec.split("=", 1)
        path = Path(path_str)
        by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    sidx = int(r.get("sample_idx", 0))
                    if sidx < args.max_k:
                        by_pid[str(r["problem_id"])].append(r)

        c_meta = 0
        c_score = 0
        for pid in sorted(by_pid):
            if pid not in prob_by_id:
                continue
            prob = prob_by_id[pid]
            all_probs[pid] = prob.problem
            rows = sorted(by_pid[pid], key=lambda x: int(x.get("sample_idx", 0)))
            for r in rows:
                sidx = int(r.get("sample_idx", 0))
                tkey = f"{cohort}|{pid}|{sidx}"
                is_trunc = bool(r.get("is_length_truncated") or r.get("finish_reason") == "length")
                norm_ans = None if is_trunc else normalize_care_answer(r.get("extracted_answer"))
                corr = bool(norm_ans and is_answer_correct(pid, norm_ans, prob.reference_answer))
                resp_txt = str(r.get("response_text") or "")
                skip_prm = bool(is_trunc or not norm_ans or not resp_txt.strip())

                rec = {
                    "trace_key": tkey,
                    "cohort": cohort,
                    "problem_id": pid,
                    "question_group_id": prob.question_group_id,
                    "source": prob.source,
                    "difficulty_tag": prob.difficulty_tag,
                    "sample_idx": sidx,
                    "is_length_truncated": is_trunc,
                    "extracted_answer": norm_ans,
                    "correct": corr,
                    "prompt_tokens": int(r.get("prompt_tokens") or 0),
                    "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
                    "output_tokens": int(r.get("output_tokens") or 0),
                    "total_tokens": int(r.get("total_tokens") or 0),
                    "latency_s": float(r.get("latency_s") or 0.0),
                    "skip_prm": skip_prm,
                }
                if not skip_prm:
                    steps = clean_steps(resp_txt)
                    if steps:
                        all_items.append([tkey, pid, steps])
                        c_score += 1
                    else:
                        rec["skip_prm"] = True
                all_meta.append(rec)
                c_meta += 1
        print(f"[{cohort}] meta={c_meta}, to_score={c_score}", flush=True)

    meta_path = args.out_dir / f"{args.prefix}_meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as fh:
        for r in all_meta:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    bundle_bytes = json.dumps({"p": all_probs, "i": all_items}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    gz_bytes = gzip.compress(bundle_bytes, compresslevel=6)
    in_path = args.out_dir / f"{args.prefix}_prm_inputs.json.gz"
    in_path.write_bytes(gz_bytes)

    summary = {
        "n_meta": len(all_meta),
        "n_to_score": len(all_items),
        "n_probs": len(all_probs),
        "gz_bytes": len(gz_bytes),
    }
    (args.out_dir / f"{args.prefix}_bundle_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
