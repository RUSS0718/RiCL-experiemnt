"""Bounded Track 2 / T9 frozen200 trace & CISC/RISC collector (strictly read-only on track2-frozen200)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.client_pool import CareSSEClient
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import (
    _load_keyed_jsonl,
    collect_cisc_conf,
    collect_risc_verify,
    collect_traces,
)
from ricl_experiment.baselines.cisc import build_math_cot_prompt

from scripts.run_wodag_v2_track2 import assert_safe_output_dir

FROZEN200_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\track2-frozen200\dataset")
DEFAULT_OUT_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_track2")


def load_frozen200_problems(dataset_dir: Path = FROZEN200_DIR) -> list[CareProblem]:
    """Load frozen200 problems + answer_key strictly read-only."""
    p_rows = [json.loads(line) for line in (dataset_dir / "problems.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    k_rows = [json.loads(line) for line in (dataset_dir / "answer_key.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    key_map = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
    out: list[CareProblem] = []
    for row in p_rows:
        pid = str(row["problem_id"])
        out.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(row["question_group_id"]),
                source=str(row["source"]),
                difficulty_tag=str(row.get("difficulty_tag") or row["source"]),
                split="track2_frozen200",
                problem=str(row["problem"]),
                reference_answer=key_map[pid],
            )
        )
    return out


def run_technical_precheck(problems: list[CareProblem], n_probs: int = 10) -> dict[str, Any]:
    """Technical endpoint connectivity & latency check ONLY (intentionally omits accuracy/metrics)."""
    from concurrent.futures import ThreadPoolExecutor

    sub = problems[:n_probs]
    summary: dict[str, Any] = {}
    for model_name in ("deepseek-v4.1-flash", "qwen3.8-flash"):
        client = CareSSEClient(model=model_name)

        def _one(idx_prob: tuple[int, CareProblem]):
            idx, prob = idx_prob
            prompt = build_math_cot_prompt(prob.problem)
            _, _, rec = client.complete_messages(
                [{"role": "user", "content": prompt}],
                role=f"precheck_{idx}",
                max_output_tokens=32768,
                reasoning_effort="high",
                temperature=0.7,
                top_p=0.95,
            )
            print(f"[precheck] {model_name} #{idx+1}/{len(sub)} ok={rec.ok} dt={rec.latency_s}s out={rec.output_tokens} fr={rec.finish_reason}", flush=True)
            return prob.problem_id, rec

        with ThreadPoolExecutor(max_workers=min(5, len(sub))) as ex:
            results = list(ex.map(_one, enumerate(sub)))

        ok_cnt = 0
        anomalies = 0
        latencies: list[float] = []
        out_tokens: list[int] = []
        finish_reasons: dict[str, int] = {}
        errors: list[str] = []

        for pid, rec in results:
            if rec.ok:
                ok_cnt += 1
                latencies.append(rec.latency_s)
                out_tokens.append(rec.output_tokens)
                finish_reasons[rec.finish_reason] = finish_reasons.get(rec.finish_reason, 0) + 1
                if rec.token_accounting_anomaly:
                    anomalies += 1
            else:
                errors.append(f"{pid}:{rec.error}")

        summary[model_name] = {
            "n_tested": len(sub),
            "http_ok": ok_cnt,
            "http_ok_rate": round(ok_cnt / max(1, len(sub)), 4),
            "mean_latency_s": round(statistics.mean(latencies), 2) if latencies else None,
            "median_latency_s": round(statistics.median(latencies), 2) if latencies else None,
            "mean_output_tokens": round(statistics.mean(out_tokens), 1) if out_tokens else None,
            "finish_reasons": finish_reasons,
            "token_accounting_anomalies": anomalies,
            "exhausted_keys": client.exhausted_keys,
            "errors": errors,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect frozen200 blind trajectories & CISC/RISC baselines.")
    parser.add_argument("--mode", choices=["precheck", "full", "baselines_only"], default="precheck")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-precheck", type=int, default=10)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--ds-workers", type=int, default=6)
    parser.add_argument("--qwen-workers", type=int, default=10)
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()

    assert_safe_output_dir(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    problems = load_frozen200_problems()

    if args.mode == "precheck":
        t0 = time.time()
        res = run_technical_precheck(problems, n_probs=args.n_precheck)
        res["elapsed_s"] = round(time.time() - t0, 2)
        out_p = args.out_dir / "precheck_technical_status.json"
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.mode == "full":
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool_ex:
            fut_ds = pool_ex.submit(
                collect_traces,
                "deepseek-v4.1-flash",
                problems,
                args.out_dir,
                k=args.k,
                max_tokens=32768,
                temperature=0.7,
                top_p=0.95,
                max_workers=args.ds_workers,
            )
            fut_qwen = pool_ex.submit(
                collect_traces,
                "qwen3.8-flash",
                problems,
                args.out_dir,
                k=args.k,
                max_tokens=32768,
                temperature=0.7,
                top_p=0.95,
                max_workers=args.qwen_workers,
            )
            fut_ds.result()
            fut_qwen.result()

    if not args.skip_baselines:
        from concurrent.futures import ThreadPoolExecutor

        def _run_ds_baselines() -> None:
            collect_cisc_conf("deepseek-v4.1-flash", problems, args.out_dir, k=args.k, max_workers=args.ds_workers)
            collect_risc_verify(
                "deepseek-v4.1-flash",
                "deepseek-v4.1-flash",
                problems,
                args.out_dir,
                k=args.k,
                k_v=4,
                label="self",
                max_workers=args.ds_workers,
            )
            collect_risc_verify(
                "qwen3.8-flash",
                "deepseek-v4.1-flash",
                problems,
                args.out_dir,
                k=args.k,
                k_v=4,
                label="cross_deepseek-v4_1-flash",
                max_workers=args.ds_workers,
            )

        def _run_qwen_baselines() -> None:
            collect_cisc_conf("qwen3.8-flash", problems, args.out_dir, k=args.k, max_workers=args.qwen_workers)
            collect_risc_verify(
                "qwen3.8-flash",
                "qwen3.8-flash",
                problems,
                args.out_dir,
                k=args.k,
                k_v=4,
                label="self",
                max_workers=args.qwen_workers,
            )
            collect_risc_verify(
                "deepseek-v4.1-flash",
                "qwen3.8-flash",
                problems,
                args.out_dir,
                k=args.k,
                k_v=4,
                label="cross_qwen3_8-flash",
                max_workers=args.qwen_workers,
            )

        with ThreadPoolExecutor(max_workers=2) as base_ex:
            f1 = base_ex.submit(_run_ds_baselines)
            f2 = base_ex.submit(_run_qwen_baselines)
            f1.result()
            f2.result()

    # Completeness summary (technical counts only)
    status: dict[str, Any] = {}
    for m in ("deepseek-v4.1-flash", "qwen3.8-flash"):
        t_path = args.out_dir / "pools" / m.replace(".", "_") / "traces.jsonl"
        existing = _load_keyed_jsonl(t_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
        status[m] = {"traces_collected": len(existing), "expected": len(problems) * args.k}
    (args.out_dir / "collection_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("Collection status:", json.dumps(status))


if __name__ == "__main__":
    main()
