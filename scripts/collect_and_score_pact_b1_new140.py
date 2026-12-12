"""Dual-Channel K=8 Collector & Colab L4 BF16 Batch Scorer for B1 BlindOmniCert-140-New.

Phases:
  - collect : Collect 4 DeepSeek + 4 Qwen3.8 traces (K=8) for ``new140_problems.jsonl``
              with atomic JSONL resume and drop cleanup, then build ``new140_prm_inputs.json.gz``.
  - score   : Score all valid non-truncated traces via remote Colab L4 ``/score`` in batches
              with atomic resume, asserting zero missing valid scores.

Offline check:
  - --dry-run-mock : Verify pool sanitization, PRM batch scoring, and zero-missing assertion locally.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gzip
import json
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.client_pool import CARE_MODELS
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import collect_traces
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError
from scripts.run_pact_p1_online_router import (
    MODEL_DS,
    MODEL_Q38,
    _HttpPrmClient,
    _refresh_hkcu_keys,
    _sanitize_pool_file,
)
from scripts.run_pact_upgrade_suite import _load_jsonl

CARE_MODELS["qwen3.8-flash"] = {
    "family": "Qwen3.8",
    "host": "api.sophnet.com",
    "api_model": "qwen3.8-flash",
    "key_order": ("SO_2", "SO_3"),
    "timeout": 1800.0,
    "socket_timeout": 120.0,
}

B1_DIR = REPO_ROOT / "results" / "pact_b1_blind260"
DS_DIR = B1_DIR / "dataset"


def _load_new140_problems() -> list[CareProblem]:
    p_rows = _load_jsonl(DS_DIR / "new140_problems.jsonl")
    k_rows = _load_jsonl(DS_DIR / "new140_answer_key.jsonl")
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
    return [
        CareProblem(
            problem_id=str(r["problem_id"]),
            question_group_id=str(r["question_group_id"]),
            source=str(r["source"]),
            difficulty_tag=str(r.get("difficulty_tag") or r["source"]),
            split="b1_new140",
            problem=str(r["problem"]),
            reference_answer=kmap[str(r["problem_id"])],
        )
        for r in p_rows
    ]


def _run_collect(probs: list[CareProblem], out_dir: Path, *, ds_workers: int, jy_workers: int) -> None:
    expected = len(probs) * 4
    for m in (MODEL_DS, MODEL_Q38):
        _sanitize_pool_file(out_dir / "pools" / m.replace(".", "_") / "traces.jsonl")

    def _fill_one(model_name: str, workers: int) -> int:
        for _pass in range(10):
            clean_n = _sanitize_pool_file(out_dir / "pools" / model_name.replace(".", "_") / "traces.jsonl")
            print(f"[b1-collect:{model_name}] pass={_pass+1} clean={clean_n}/{expected}", flush=True)
            if clean_n >= expected:
                return clean_n
            try:
                collect_traces(
                    model_name, probs, out_dir, k=4, max_tokens=32768, temperature=0.7, top_p=0.95, max_workers=workers
                )
            except AllKeysExhaustedError as exc:
                print(f"[b1-collect:{model_name}] transient/key error: {exc}", flush=True)
                time.sleep(10)
            except Exception as exc:
                print(f"[b1-collect:{model_name}] warning on pass {_pass+1}: {exc}", flush=True)
                time.sleep(5)
        return _sanitize_pool_file(out_dir / "pools" / model_name.replace(".", "_") / "traces.jsonl")

    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_fill_one, MODEL_DS, ds_workers)
        fb = ex.submit(_fill_one, MODEL_Q38, jy_workers)
        ca, cb = fa.result(), fb.result()

    print(f"[b1-collect] Final cleaned trace counts: DS={ca}/{expected}, Q38={cb}/{expected}", flush=True)
    if ca < expected or cb < expected:
        raise RuntimeError(f"Incomplete B1 new140 pools: DS={ca}/{expected}, Q38={cb}/{expected}")

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_prm_bundle.py"),
            "--problems",
            str(DS_DIR / "new140_problems.jsonl"),
            "--answer-key",
            str(DS_DIR / "new140_answer_key.jsonl"),
            "--pool",
            f"deepseek={out_dir / 'pools' / MODEL_DS.replace('.', '_') / 'traces.jsonl'}",
            "--pool",
            f"qwen3_8={out_dir / 'pools' / MODEL_Q38.replace('.', '_') / 'traces.jsonl'}",
            "--max-k",
            "4",
            "--out-dir",
            str(out_dir),
            "--prefix",
            "new140",
        ],
        check=True,
    )
    print(f"[b1-collect] PRM bundle ready -> {out_dir / 'new140_prm_inputs.json.gz'}", flush=True)


def _run_score(prm_client: _HttpPrmClient, out_dir: Path, *, batch_size: int = 8) -> None:
    gz_path = out_dir / "new140_prm_inputs.json.gz"
    meta_path = out_dir / "new140_meta.jsonl"
    if not gz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing bundle/meta: {gz_path}, {meta_path}")

    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    probs_map: dict[str, str] = raw["p"]
    items: list[list[Any]] = raw["i"]

    scores_dir = out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    s2b_path = scores_dir / "new140_stage2b_scores.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if s2b_path.exists():
        for line in s2b_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("skipped"):
                    existing[str(rec["trace_key"])] = rec

    missing = [[tk, pid, steps] for tk, pid, steps in items if str(tk) not in existing]
    print(f"[b1-score] Bundle items={len(items)}, cached={len(existing)}, missing={len(missing)}", flush=True)

    t0 = time.perf_counter()
    for i in range(0, len(missing), batch_size):
        chunk = missing[i : i + batch_size]
        payload = [{"trace_key": tk, "problem": probs_map[pid], "steps": steps, "skip_prm": False} for tk, pid, steps in chunk]
        res_list, http_s = prm_client.score_items(payload)
        with s2b_path.open("a", encoding="utf-8") as fh:
            for r in res_list:
                existing[str(r["trace_key"])] = r
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[b1-score] {min(i + batch_size, len(missing))}/{len(missing)} batch_http={http_s:.2f}s elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    final_rows = [existing[str(tk)] for tk, _, _ in items if str(tk) in existing]
    if len(final_rows) != len(items):
        raise RuntimeError(f"Missing bundle scores: {len(final_rows)}/{len(items)}")

    meta_rows = _load_jsonl(meta_path)
    missing_valid = [
        str(r["trace_key"])
        for r in meta_rows
        if (not r.get("skip_prm")) and (not r.get("is_length_truncated")) and str(r["trace_key"]) not in existing
    ]
    assert not missing_valid, f"Missing scores for valid meta rows: {missing_valid[:5]}"

    tmp = s2b_path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")
    tmp.replace(s2b_path)
    print(f"[b1-score] COMPLETE: {len(final_rows)}/{len(items)} valid scores saved (missing_valid=0) -> {s2b_path}", flush=True)


def _run_dry_run_mock() -> None:
    from scripts.colab_l4_prm_service import _ThreadingHTTPServer, _make_handler

    def _mock_score(problem: str, steps: list[str], trace_key: str, skip_prm: bool) -> dict[str, Any]:
        return {"trace_key": trace_key, "ep1_prob": 0.85, "ep1_margin": 1.7, "prm_last": 0.85, "n_steps": len(steps), "n_tokens": 50, "skipped": False, "latency_ms": 0.5}

    handler = _make_handler(health_fn=lambda: {"ok": True, "gpu": "MOCK"}, score_fn=_mock_score, auth_token="mocktok")
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p1, p2 = "b260_omni_45_50__000", "b260_omni_45_50__001"
            meta = [
                {"trace_key": f"deepseek|{p1}|0", "skip_prm": False, "is_length_truncated": False},
                {"trace_key": f"qwen3_8|{p1}|0", "skip_prm": False, "is_length_truncated": False},
                {"trace_key": f"deepseek|{p2}|0", "skip_prm": True, "is_length_truncated": True},
            ]
            (tdir / "new140_meta.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n", encoding="utf-8")
            bundle = {
                "p": {p1: "Compute 1+1.", p2: "Compute 2+2."},
                "i": [[f"deepseek|{p1}|0", p1, ["Step 1: 2"]], [f"qwen3_8|{p1}|0", p1, ["Step 1: 2"]]],
            }
            with gzip.open(tdir / "new140_prm_inputs.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(bundle, fh)
            cli = _HttpPrmClient(f"http://127.0.0.1:{port}", auth_token="mocktok")
            _run_score(cli, tdir, batch_size=1)
            scored = _load_jsonl(tdir / "scores" / "new140_stage2b_scores.jsonl")
            assert len(scored) == 2
        print("[b1-collect-score] --dry-run-mock PASSED.", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect K=8 traces & score via Colab L4 for B1 BlindOmniCert-140-New.")
    parser.add_argument("--phase", choices=("collect", "score"), default="collect")
    parser.add_argument("--prm-url", default="https://tuition-assume-thats-yarn.trycloudflare.com")
    parser.add_argument("--auth-token", default=os.environ.get("PRM_AUTH_TOKEN", "pact_l4_20261210"))
    parser.add_argument("--ds-workers", type=int, default=6)
    parser.add_argument("--jy-workers", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dry-run-mock", action="store_true")
    args = parser.parse_args()

    if args.dry_run_mock:
        _run_dry_run_mock()
        return

    B1_DIR.mkdir(parents=True, exist_ok=True)
    refreshed = _refresh_hkcu_keys(["SO_2", "SO_3", "API_KEY_GUO"])
    print(f"[b1] Refreshed HKCU keys: {refreshed}", flush=True)

    if args.phase == "collect":
        probs = _load_new140_problems()
        _run_collect(probs, B1_DIR, ds_workers=args.ds_workers, jy_workers=args.jy_workers)
        return

    cli = _HttpPrmClient(args.prm_url, auth_token=args.auth_token)
    health = cli.check_health()
    print(f"[b1-score] PRM health OK: {json.dumps(health)}", flush=True)
    _run_score(cli, B1_DIR, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
