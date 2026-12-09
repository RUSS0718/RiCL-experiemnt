"""Step 1b of WP-14: Concurrent dual-channel API trajectory collector for BlindHard-112."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import collect_traces
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError

OUT_DIR = REPO_ROOT / "results" / "pact_wp14_blind"
DS_DIR = OUT_DIR / "dataset"


def _load_problems(dataset_dir: Path) -> list[CareProblem]:
    p_rows = [json.loads(l) for l in (dataset_dir / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    k_rows = [json.loads(l) for l in (dataset_dir / "answer_key.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
    out: list[CareProblem] = []
    for r in p_rows:
        pid = str(r["problem_id"])
        out.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=str(r["source"]),
                difficulty_tag=str(r.get("difficulty_tag") or r["source"]),
                split="wp14_blind",
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect WP-14 BlindHard DS x Q38 traces via parallel channels.")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--ds-workers", type=int, default=6)
    parser.add_argument("--jy-workers", type=int, default=4)
    args = parser.parse_args()

    probs = _load_problems(DS_DIR)
    status: dict[str, Any] = {
        "n_problems": len(probs),
        "k_per_model": args.k,
        "expected_per_model": len(probs) * args.k,
        "channels": {},
    }

    def _run_model(ch_name: str, model_name: str, workers: int) -> None:
        t0 = time.time()
        try:
            recs = collect_traces(
                model_name,
                probs,
                OUT_DIR,
                k=args.k,
                max_tokens=32768,
                temperature=0.7,
                top_p=0.95,
                max_workers=workers,
            )
            status["channels"][ch_name] = {
                "model": model_name,
                "ok": len(recs) == len(probs) * args.k,
                "collected": len(recs),
                "expected": len(probs) * args.k,
                "elapsed_s": round(time.time() - t0, 1),
            }
        except AllKeysExhaustedError as exc:
            status["channels"][ch_name] = {
                "model": model_name,
                "ok": False,
                "halted_exhausted": True,
                "elapsed_s": round(time.time() - t0, 1),
                "error": str(exc),
            }
            print(f"[{ch_name}] Key exhausted: {exc}", flush=True)
        except Exception as exc:
            status["channels"][ch_name] = {
                "model": model_name,
                "ok": False,
                "elapsed_s": round(time.time() - t0, 1),
                "error": str(exc),
            }
            print(f"[{ch_name}] Error: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_run_model, "channel_a_ds", "deepseek-v4.1-flash", args.ds_workers)
        fb = ex.submit(_run_model, "channel_b_q38", "qwen3.8-flash", args.jy_workers)
        fa.result()
        fb.result()

    (OUT_DIR / "collection_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[WP14 COLLECTION COMPLETE]", json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
