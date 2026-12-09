"""Parallel API collector for Phase 4 (#60) and Phase 2 (#58) API LLM-as-a-Judge.

Runs two decoupled concurrent channels so API_KEY_GUO (DeepSeek) never blocks on
JIYUAN_BU1 (Qwen / GLM / MiMo):
  Channel A (API_KEY_GUO):
    1) fresh2025 (N=60) deepseek-v4.1-flash (K=4)
    2) gpqa_diamond (N=198) deepseek-v4.1-flash (K=4)
  Channel B (JIYUAN_BU1, priority order):
    1) fresh2025 (N=60) qwen3.8-flash (K=4)
    2) glm_frozen200 (N=200) glm-5.3-flash (K=4)
    3) gpqa_diamond (N=198) qwen3.8-flash (K=4)
    4) frozen200 (1,563 valid traces) mimo-v2.6-flash LLM-as-a-Judge
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.client_pool import CareSSEClient
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, collect_traces
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError

FROZEN200_DATASET = Path(r"D:\project\RiCL-woDAG-v2\results\track2-frozen200\dataset")
FROZEN200_PRM_GZ = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_track2\prm\frozen200_prm_inputs.json.gz")
PHASE4_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase4")
PHASE2_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase2")


def _load_problems(dataset_dir: Path, split_name: str) -> list[CareProblem]:
    with (dataset_dir / "problems.jsonl").open("r", encoding="utf-8") as fh:
        p_rows = [json.loads(l) for l in fh if l.strip()]
    with (dataset_dir / "answer_key.jsonl").open("r", encoding="utf-8") as fh:
        k_rows = [json.loads(l) for l in fh if l.strip()]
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
                split=split_name,
                problem=str(row["problem"]),
                reference_answer=key_map[pid],
            )
        )
    return out


def _parse_judge_reply(txt: str) -> tuple[str | None, float]:
    raw = str(txt or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            ver = str(obj.get("verdict", "")).strip().lower()
            conf = float(obj.get("confidence", 50.0))
            conf = max(0.0, min(100.0, conf)) / 100.0
            if ver in ("yes", "true", "correct"):
                return "yes", 0.5 + 0.5 * conf if conf <= 1.0 else conf
            if ver in ("no", "false", "wrong", "incorrect"):
                return "no", 0.5 - 0.5 * conf if conf <= 1.0 else 1.0 - conf
        except Exception:
            pass
    low = raw.lower()
    if "yes" in low and "no" not in low:
        return "yes", 0.85
    if "no" in low and "yes" not in low:
        return "no", 0.15
    return None, 0.50


def collect_mimo_judge_frozen200(
    max_workers: int = 8,
    *,
    max_output_tokens: int = 2048,
    repair_failed: bool = False,
) -> dict[str, Any]:
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    out_p = PHASE2_DIR / "mimo_judge_frozen200.jsonl"
    with gzip.open(FROZEN200_PRM_GZ, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    probs, items = raw["p"], raw["i"]

    if repair_failed and out_p.exists():
        kept_by_tk: dict[str, dict[str, Any]] = {}
        raw_cnt = 0
        with out_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                raw_cnt += 1
                rec = json.loads(line)
                if rec.get("parsed_ok") and rec.get("verdict") in ("yes", "no"):
                    kept_by_tk[str(rec["trace_key"])] = rec
        tmp_p = out_p.with_suffix(".jsonl.tmp")
        with tmp_p.open("w", encoding="utf-8") as fh:
            for rec in kept_by_tk.values():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_p.replace(out_p)
        print(
            f"[mimo-judge] repair_failed: kept {len(kept_by_tk)}/{raw_cnt} valid records, dropped {raw_cnt - len(kept_by_tk)}",
            flush=True,
        )

    done = _load_keyed_jsonl(out_p, lambda r: str(r["trace_key"]))
    todo = [it for it in items if it[0] not in done]
    print(f"[mimo-judge] total={len(items)}, already_done={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return {"total": len(items), "done": len(done), "halted": False}

    client = CareSSEClient(model="mimo-v2.6-flash")
    lock = threading.Lock()
    halted = False
    completed = len(done)

    def _one(it: list[Any]) -> None:
        nonlocal completed
        tk, pid, steps = it
        sol = "\n\n".join(steps)
        if len(sol) > 16000:
            sol = sol[:4000] + "\n...\n" + sol[-12000:]
        sys_msg = (
            "You are a strict mathematical verifier. Evaluate whether the candidate solution and final answer are completely correct. "
            'Respond strictly in JSON: {"verdict": "Yes" or "No", "confidence": <integer 0-100>}.'
        )
        usr_msg = f"Problem:\n{probs[pid]}\n\nCandidate Solution:\n{sol}\n\nVerify correctness and reply with JSON only:"
        txt, _, rec = client.complete_messages(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            role="mimo_judge",
            max_output_tokens=max_output_tokens,
            reasoning_effort="low",
            temperature=0.0,
            top_p=1.0,
        )
        verdict, prob_correct = _parse_judge_reply(txt)
        row = {
            "trace_key": tk,
            "problem_id": pid,
            "model": "mimo-v2.6-flash",
            "verdict": verdict,
            "judge_prob": round(prob_correct, 6),
            "ok": bool(rec.ok),
            "parsed_ok": verdict is not None,
            "prompt_tokens": int(rec.prompt_tokens),
            "output_tokens": int(rec.output_tokens),
            "total_tokens": int(rec.total_tokens),
            "latency_s": float(rec.latency_s),
            "key_env": rec.key_env,
            "error": rec.error,
        }
        with lock:
            with out_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            completed += 1
            if completed % 50 == 0 or completed == len(items):
                print(f"[mimo-judge] {completed}/{len(items)} last_verdict={verdict} prob={prob_correct:.2f} key={rec.key_env}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_one, it) for it in todo]
            for fut in as_completed(futs):
                fut.result()
    except AllKeysExhaustedError as e:
        halted = True
        print(f"[mimo-judge] halted on key exhaustion: {e}", flush=True)
    return {"total": len(items), "done": completed, "halted": halted}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Phase 4 trajectories & Phase 2 MiMo judge in parallel channels.")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--ds-workers", type=int, default=6)
    parser.add_argument("--jy-workers", type=int, default=4)
    parser.add_argument("--mimo-workers", type=int, default=6)
    parser.add_argument("--mimo-only", action="store_true")
    parser.add_argument("--repair-failed", action="store_true")
    parser.add_argument("--mimo-max-tokens", type=int, default=2048)
    args = parser.parse_args()

    if args.mimo_only:
        res = collect_mimo_judge_frozen200(
            max_workers=args.mimo_workers,
            max_output_tokens=args.mimo_max_tokens,
            repair_failed=args.repair_failed,
        )
        print("[MIMO JUDGE COMPLETE]", json.dumps(res), flush=True)
        return

    fresh_probs = _load_problems(PHASE4_DIR / "fresh2025" / "dataset", "phase4_fresh2025")
    frozen_probs = _load_problems(FROZEN200_DATASET, "phase4_glm_frozen200")
    gpqa_probs = _load_problems(PHASE4_DIR / "gpqa_diamond" / "dataset", "phase4_gpqa_diamond")

    status: dict[str, Any] = {"channel_a": {}, "channel_b": {}}

    def _run_channel_a() -> None:
        for name, probs, out_d in (
            ("fresh2025", fresh_probs, PHASE4_DIR / "fresh2025"),
            ("gpqa_diamond", gpqa_probs, PHASE4_DIR / "gpqa_diamond"),
        ):
            t0 = time.time()
            try:
                collect_traces(
                    "deepseek-v4.1-flash",
                    probs,
                    out_d,
                    k=args.k,
                    max_tokens=32768,
                    temperature=0.7,
                    top_p=0.95,
                    max_workers=args.ds_workers,
                )
                status["channel_a"][name] = {"ok": True, "elapsed_s": round(time.time() - t0, 1)}
            except Exception as e:
                status["channel_a"][name] = {"ok": False, "error": str(e)}
                print(f"[channel_a:{name}] ERR: {e}", flush=True)

    def _run_channel_b() -> None:
        tasks = [
            ("fresh2025_qwen3.8", "qwen3.8-flash", fresh_probs, PHASE4_DIR / "fresh2025"),
            ("glm_frozen200_glm5.3", "glm-5.3-flash", frozen_probs, PHASE4_DIR / "glm_frozen200"),
            ("gpqa_diamond_qwen3.8", "qwen3.8-flash", gpqa_probs, PHASE4_DIR / "gpqa_diamond"),
        ]
        for label, model_name, probs, out_d in tasks:
            t0 = time.time()
            try:
                collect_traces(
                    model_name,
                    probs,
                    out_d,
                    k=args.k,
                    max_tokens=32768,
                    temperature=0.7,
                    top_p=0.95,
                    max_workers=args.jy_workers,
                )
                status["channel_b"][label] = {"ok": True, "elapsed_s": round(time.time() - t0, 1)}
            except AllKeysExhaustedError as e:
                status["channel_b"][label] = {"ok": False, "halted_exhausted": True, "error": str(e)}
                print(f"[channel_b:{label}] key exhausted: {e}", flush=True)
                return
            except Exception as e:
                status["channel_b"][label] = {"ok": False, "error": str(e)}
                print(f"[channel_b:{label}] ERR: {e}", flush=True)

        status["channel_b"]["mimo_judge"] = collect_mimo_judge_frozen200(
            max_workers=args.mimo_workers,
            max_output_tokens=args.mimo_max_tokens,
            repair_failed=args.repair_failed,
        )

    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_run_channel_a)
        fb = ex.submit(_run_channel_b)
        fa.result()
        fb.result()

    (PHASE4_DIR / "phase4_collection_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("[PHASE4 COLLECTION COMPLETE]", json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
