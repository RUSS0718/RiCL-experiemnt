"""WP-14 Step 2b: Resilient dual-channel API collector for BlindDeepMath-100.

Refreshes updated API keys from Windows HKCU Registry into os.environ, uses JIYUAN_1..3
for Q38, and cleans any incomplete/mid-stream-dropped (ok=False or finish_reason=='unknown')
records before & after each retry pass so unstable DS drops are cleanly retried.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _refresh_hkcu_keys(key_names: list[str]) -> list[str]:
    refreshed: list[str] = []
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as rk:
            for name in key_names:
                try:
                    val, _ = winreg.QueryValueEx(rk, name)
                    sval = str(val or "").strip()
                    if sval:
                        os.environ[name] = sval
                        refreshed.append(name)
                except OSError:
                    pass
    return refreshed


_REFRESHED = _refresh_hkcu_keys(["JIYUAN_1", "JIYUAN_2", "JIYUAN_3", "API_KEY_GUO"])

from ricl_experiment.care_study.client_pool import CARE_MODELS
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import collect_traces
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError

CARE_MODELS["qwen3.8-flash"]["key_order"] = ("JIYUAN_1", "JIYUAN_2", "JIYUAN_3")

OUT_DIR = REPO_ROOT / "results" / "pact_wp14_deepmath100"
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
                split="wp14_dm100",
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    return out


def _sanitize_pool_jsonl(model_name: str) -> tuple[int, int]:
    """Remove failed or mid-stream-dropped (finish_reason=='unknown') rows atomically; return (kept, dropped)."""
    t_path = OUT_DIR / "pools" / model_name.replace(".", "_") / "traces.jsonl"
    if not t_path.exists():
        return 0, 0
    kept_map: dict[tuple[str, int], dict[str, Any]] = {}
    dropped = 0
    for line in t_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fr = str(rec.get("finish_reason") or "").strip().lower()
        has_body = bool(str(rec.get("response_text") or "").strip() or int(rec.get("reasoning_chars") or 0) > 0)
        if (not rec.get("ok")) or fr == "unknown" or (not has_body):
            dropped += 1
            continue
        kept_map[(str(rec["problem_id"]), int(rec["sample_idx"]))] = rec
    if dropped > 0:
        tmp = t_path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept_map.values()) + ("\n" if kept_map else ""), encoding="utf-8")
        tmp.replace(t_path)
    return len(kept_map), dropped


def _run_resilient(model_name: str, probs: list[CareProblem], k: int, workers: int, max_passes: int) -> dict[str, Any]:
    expected = len(probs) * k
    t0 = time.time()
    total_dropped = 0
    last_err = ""

    for p_idx in range(max_passes):
        kept_before, dr0 = _sanitize_pool_jsonl(model_name)
        total_dropped += dr0
        if dr0 > 0:
            print(f"[dm100:{model_name}] pass {p_idx+1}: pruned {dr0} incomplete/unknown rows (clean={kept_before}/{expected})", flush=True)
        if kept_before >= expected:
            return {"model": model_name, "ok": True, "collected": kept_before, "expected": expected, "passes": p_idx, "dropped_unknown": total_dropped, "elapsed_s": round(time.time() - t0, 1)}

        try:
            collect_traces(model_name, probs, OUT_DIR, k=k, max_tokens=32768, temperature=0.7, top_p=0.95, max_workers=workers)
        except AllKeysExhaustedError as exc:
            kept_now, dr1 = _sanitize_pool_jsonl(model_name)
            total_dropped += dr1
            print(f"[dm100:{model_name}] AllKeysExhaustedError: {exc} (clean={kept_now}/{expected})", flush=True)
            return {
                "model": model_name,
                "ok": kept_now >= expected,
                "halted_exhausted": True,
                "collected": kept_now,
                "expected": expected,
                "passes": p_idx + 1,
                "dropped_unknown": total_dropped,
                "error": str(exc),
                "elapsed_s": round(time.time() - t0, 1),
            }
        except Exception as exc:
            last_err = str(exc)
            print(f"[dm100:{model_name}] pass {p_idx+1} error: {exc}", flush=True)

        kept_after, dr1 = _sanitize_pool_jsonl(model_name)
        total_dropped += dr1
        if dr1 > 0:
            print(f"[dm100:{model_name}] pass {p_idx+1} post-clean dropped {dr1} unknown/failed rows (clean={kept_after}/{expected})", flush=True)
        if kept_after >= expected:
            return {"model": model_name, "ok": True, "collected": kept_after, "expected": expected, "passes": p_idx + 1, "dropped_unknown": total_dropped, "elapsed_s": round(time.time() - t0, 1)}
        time.sleep(15)

    kept_end, dr_end = _sanitize_pool_jsonl(model_name)
    total_dropped += dr_end
    return {
        "model": model_name,
        "ok": kept_end >= expected,
        "collected": kept_end,
        "expected": expected,
        "passes": max_passes,
        "dropped_unknown": total_dropped,
        "last_error": last_err,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect WP-14 BlindDeepMath-100 traces cleanly with drop recovery.")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--ds-workers", type=int, default=3)
    parser.add_argument("--jy-workers", type=int, default=3)
    parser.add_argument("--only", choices=("all", "ds", "q38"), default="all")
    parser.add_argument("--max-passes", type=int, default=6)
    args = parser.parse_args()

    print(f"[dm100] Refreshed HKCU keys: {_REFRESHED}", flush=True)
    probs = _load_problems(DS_DIR)
    status: dict[str, Any] = {
        "refreshed_keys": _REFRESHED,
        "n_problems": len(probs),
        "k_per_model": args.k,
        "expected_per_model": len(probs) * args.k,
        "channels": {},
    }

    if args.only == "all":
        with ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(_run_resilient, "deepseek-v4.1-flash", probs, args.k, args.ds_workers, args.max_passes)
            fb = ex.submit(_run_resilient, "qwen3.8-flash", probs, args.k, args.jy_workers, args.max_passes)
            status["channels"]["channel_a_ds"] = fa.result()
            status["channels"]["channel_b_q38"] = fb.result()
        st_name = "collection_status.json"
    elif args.only == "ds":
        status["channels"]["channel_a_ds"] = _run_resilient("deepseek-v4.1-flash", probs, args.k, args.ds_workers, args.max_passes)
        st_name = "collection_status_ds.json"
    else:
        status["channels"]["channel_b_q38"] = _run_resilient("qwen3.8-flash", probs, args.k, args.jy_workers, args.max_passes)
        st_name = "collection_status_q38.json"

    (OUT_DIR / st_name).write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[DM100 COLLECTION COMPLETE]", json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
