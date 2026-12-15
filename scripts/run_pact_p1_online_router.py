"""P1 Real Online API Execution Controller (CertPACT_Tri248_m1.0 vs Online Fixed-K4) & K=8 Top-Up.

Reuses project SSE clients (deepseek-v4.1-flash via API_KEY_GUO + qwen3.8-flash via JIYUAN_1..3)
and connects over HTTP /score to the remote BF16 PRM service (e.g. Colab L4 via cloudflared).

Phases:
  - online-pact     : Execute true sequential 2->4->8 routing with live HTTP PRM scoring & exact
                      algebraic futility pruning (ub_cluster < tau -> early abstain), saving
                      wall-clock breakdowns + atomic resume pools & live s2b scores.
  - online-fixedk4  : Execute true parallel Fixed-K4 API + live HTTP PRM batch scoring on the
                      first N problems (default 30) for clean wall-clock E2E comparison.
  - topup-k8        : Complete remaining traces up to full K=8 (4 DS + 4 Q38) across all 120
                      BlindOmniCert-120 problems and export blind120_prm_inputs.json.gz.

Offline check:
  - --dry-run-mock  : Run end-to-end 4-problem online-pact + online-fixedk4 against an in-process
                      mock generator + local HTTP /score test server (no API, no workspace pollution).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import gzip
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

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

from ricl_experiment.baselines.cisc import build_math_cot_prompt
from ricl_experiment.care_study.client_pool import CARE_MODELS, CareSSEClient
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, collect_traces, normalize_care_answer
from ricl_experiment.evaluation.answer import extract_final_answer
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError, CallRecord
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from ricl_experiment.runtime.providers.track1 import AIGCPRO_HOST

CARE_MODELS["qwen3.8-flash"]["key_order"] = ("JIYUAN_1", "JIYUAN_2", "JIYUAN_3")
CARE_MODELS["deepseek-v4.1-flash-1017"] = {
    "family": "DeepSeek-v4.1",
    "host": AIGCPRO_HOST,
    "api_model": "deepseek-v4.1-flash",
    "key_order": ("API_KEY_GUO",),
    "timeout": 1800.0,
    "socket_timeout": 120.0,
}

P1_DIR = REPO_ROOT / "results" / "pact_p1_blind120"
DS_DIR = P1_DIR / "dataset"
LOCK_PATH = REPO_ROOT / "results" / "pact_p0_frontier" / "preregistration_lock_certified_pact.json"
MODEL_DS = "deepseek-v4.1-flash-1017"
MODEL_Q38 = "qwen3.8-flash"
COHORT_TO_MODEL = {"deepseek": MODEL_DS, "qwen3_8": MODEL_Q38}


def _load_problems(limit: int | None = None, stratified_limit: int = 0) -> list[CareProblem]:
    p_rows = [json.loads(l) for l in (DS_DIR / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    k_rows = [json.loads(l) for l in (DS_DIR / "answer_key.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in k_rows}
    all_probs: list[CareProblem] = []
    for r in p_rows:
        pid = str(r["problem_id"])
        all_probs.append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r["question_group_id"]),
                source=str(r["source"]),
                difficulty_tag=str(r.get("difficulty_tag") or r["source"]),
                split="p1_blind120",
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )
    if stratified_limit > 0:
        by_src: dict[str, list[CareProblem]] = collections.defaultdict(list)
        for p in all_probs:
            by_src[p.source].append(p)
        bands = sorted(by_src.keys())
        per_band = stratified_limit // max(1, len(bands))
        rem = stratified_limit % max(1, len(bands))
        chosen: list[CareProblem] = []
        for idx, b in enumerate(bands):
            take = per_band + (1 if idx < rem else 0)
            chosen.extend(by_src[b][:take])
        return chosen
    return all_probs[:limit] if limit else all_probs


class _HttpPrmClient:
    """Thin HTTP client calling Colab /score (or local mock /score) with retries."""

    def __init__(self, base_url: str, *, auth_token: str = "", timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth_token = auth_token.strip()
        self.timeout_s = float(timeout_s)

    def check_health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def score_items(self, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        if not items:
            return [], 0.0
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        body = json.dumps({"items": items}, ensure_ascii=False).encode("utf-8")

        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(f"{self.base_url}/score", data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if not payload.get("ok"):
                    raise RuntimeError(f"PRM server error: {payload}")
                return list(payload["results"]), round(time.perf_counter() - t0, 4)
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"HTTP /score failed after retries: {last_exc}") from last_exc


def _is_valid_trace_record(rec: dict[str, Any]) -> bool:
    fr = str(rec.get("finish_reason") or "").strip().lower()
    has_body = bool(str(rec.get("response_text") or "").strip() or int(rec.get("reasoning_chars") or 0) > 0)
    return bool(rec.get("ok")) and (fr != "unknown") and has_body


def _build_trace_dict(prob: CareProblem, model: str, s_idx: int, text: str, r_text: str, rec: CallRecord) -> dict[str, Any]:
    ans_raw = extract_final_answer(text if rec.ok and text else None)
    ans = normalize_care_answer(ans_raw) if (ans_raw is not None and rec.ok) else None
    is_trunc = bool(rec.ok and str(rec.finish_reason) in ("length", "reasoning_capped"))
    is_err = (not rec.ok) or ((not is_trunc) and (ans is None))
    correct = bool(ans and is_answer_correct(prob.problem_id, ans, prob.reference_answer))
    comp_tokens = max(0, int(rec.output_tokens) - int(rec.reasoning_tokens))
    return {
        "problem_id": prob.problem_id,
        "question_group_id": prob.question_group_id,
        "source": prob.source,
        "difficulty_tag": prob.difficulty_tag,
        "split": prob.split,
        "model": model,
        "sample_idx": s_idx,
        "prompt_tokens": int(rec.prompt_tokens),
        "reasoning_tokens": int(rec.reasoning_tokens),
        "output_tokens": int(rec.output_tokens),
        "completion_tokens": comp_tokens,
        "total_tokens": int(rec.total_tokens),
        "finish_reason": rec.finish_reason,
        "is_length_truncated": is_trunc,
        "is_parse_or_exec_empty": is_err,
        "extracted_answer": ans,
        "correct": correct,
        "response_text": text,
        "reasoning_chars": len(r_text),
        "latency_s": rec.latency_s,
        "key_env": rec.key_env,
        "ok": rec.ok,
        "error": rec.error,
    }


def _generate_clean_trace(
    prob: CareProblem,
    model: str,
    s_idx: int,
    client: Any,
    *,
    max_tokens: int = 32768,
    max_drop_retries: int = 1,
) -> tuple[dict[str, Any], int]:
    """Call CareSSEClient (or mock client) with mid-stream unknown drop retry recovery."""
    prompt = build_math_cot_prompt(prob.problem)
    retries = 0
    last_tr: dict[str, Any] | None = None
    for attempt in range(max_drop_retries + 1):
        if attempt > 0:
            retries += 1
        text, r_text, rec = client.complete_messages(
            [{"role": "user", "content": prompt}],
            role=f"p1_s{s_idx}",
            max_output_tokens=max_tokens,
            reasoning_effort="high",
            temperature=0.7,
            top_p=0.95,
        )
        tr = _build_trace_dict(prob, model, s_idx, text, r_text, rec)
        last_tr = tr
        if _is_valid_trace_record(tr):
            return tr, retries
        print(
            f"  [retry:{prob.problem_id}|{model}|s={s_idx}] attempt={attempt+1}/{max_drop_retries+1} "
            f"ok={rec.ok} fr={rec.finish_reason} err={rec.error} dt={rec.latency_s}s",
            flush=True,
        )
    return last_tr or _build_trace_dict(
        prob, model, s_idx, "", "", CallRecord(role=f"p1_s{s_idx}", model=model, key_env="none", ok=False, error="unknown_drop")
    ), retries


def _score_live_traces(
    prob: CareProblem,
    cohort_traces: list[tuple[str, dict[str, Any]]],
    prm_client: _HttpPrmClient,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Score valid traces over live HTTP /score and skip truncated/empty traces consistently."""
    payload_items = []
    score_rows: dict[str, dict[str, Any]] = {}
    for cohort, tr in cohort_traces:
        tk = f"{cohort}|{prob.problem_id}|{int(tr['sample_idx'])}"
        is_trunc = bool(tr.get("is_length_truncated") or tr.get("finish_reason") == "length")
        norm_ans = None if is_trunc else normalize_care_answer(tr.get("extracted_answer"))
        resp_txt = str(tr.get("response_text") or "")
        skip_prm = bool(is_trunc or not norm_ans or not resp_txt.strip())
        if skip_prm:
            score_rows[tk] = {
                "trace_key": tk,
                "ep1_prob": 0.0,
                "ep1_margin": -40.0,
                "prm_last": 0.0,
                "n_steps": 0,
                "n_tokens": 0,
                "skipped": True,
                "latency_ms": 0.0,
            }
        else:
            payload_items.append({"trace_key": tk, "problem": prob.problem, "response_text": resp_txt, "skip_prm": False})

    res_list, http_s = prm_client.score_items(payload_items)
    for r in res_list:
        tk = str(r["trace_key"])
        score_rows[tk] = r
    return score_rows, http_s


def _run_online_pact_one_problem(
    prob: CareProblem,
    clients: dict[str, Any],
    prm_client: _HttpPrmClient,
    *,
    tau: float,
    shrink_m: float,
    pool_lock: threading.Lock,
    out_dir: Path,
    write_pools: bool = True,
) -> dict[str, Any]:
    """Execute true live 2->4->8 CertPACT_Tri248_m1.0 for one problem with wall-clock timing."""
    t_prob_0 = time.perf_counter()
    ds_name, q_name = MODEL_DS, MODEL_Q38
    all_cohort_traces: list[tuple[str, dict[str, Any]]] = []
    all_score_rows: dict[str, dict[str, Any]] = {}
    retries_total = 0

    def _run_tier(jobs: list[tuple[str, int]]) -> tuple[float, float]:
        nonlocal retries_total
        tg0 = time.perf_counter()
        tier_items: list[tuple[str, dict[str, Any]]] = []
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            futs = [
                (coh, ex.submit(_generate_clean_trace, prob, COHORT_TO_MODEL[coh], s_idx, clients[coh]))
                for coh, s_idx in jobs
            ]
            for coh, fut in futs:
                tr, r_cnt = fut.result()
                retries_total += r_cnt
                tier_items.append((coh, tr))
        gen_s = round(time.perf_counter() - tg0, 4)

        sc_map, prm_http_s = _score_live_traces(prob, tier_items, prm_client)
        all_cohort_traces.extend(tier_items)
        all_score_rows.update(sc_map)
        return gen_s, prm_http_s

    def _tier_decision(prefix_pairs: list[tuple[str, dict[str, Any]]], k_sz: int) -> tuple[bool, bool, float, float, Any]:
        trs = [tr for _, tr in prefix_pairs]
        ws = [
            float(all_score_rows[f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"]["ep1_prob"])
            for coh, tr in prefix_pairs
        ]
        res, tpcs = compute_tpcs_support(trs, ws, variant="full_tpcs")
        sk = tpcs * (float(k_sz) / (float(k_sz) + shrink_m))
        ub = (float(k_sz) * tpcs + float(8 - k_sz)) / (8.0 + shrink_m)
        canons = ensure_canonical_answers(trs)
        agree_t1 = False
        if k_sz == 2:
            ok0 = (not trs[0].get("is_length_truncated")) and (canons[0] is not None)
            ok1 = (not trs[1].get("is_length_truncated")) and (canons[1] is not None)
            agree_t1 = bool(ok0 and ok1 and canons[0] == canons[1])
        return agree_t1, res["majority_answer"] is not None, float(sk), float(ub), res

    # Tier-1 (K=2)
    t1_gen_s, t1_prm_s = _run_tier([("deepseek", 0), ("qwen3_8", 0)])
    agree1, has2, s2, ub2, r2 = _tier_decision(all_cohort_traces, 2)
    print(f"  [{prob.problem_id}] Tier-1 done gen={t1_gen_s:.1f}s prm={t1_prm_s:.2f}s s2={s2:.3f} ub2={ub2:.3f} agree={agree1}", flush=True)
    t2_gen_s = t2_prm_s = t3_gen_s = t3_prm_s = 0.0

    if agree1 and has2 and s2 >= tau:
        exit_reason, k_used = "T1_ACCEPT", 2
        accepted, corr, conf = True, bool(r2["majority_correct"]), s2
    elif ub2 < tau:
        exit_reason, k_used = "T1_PRUNE_ABSTAIN", 2
        accepted, corr, conf = False, False, s2
    else:
        # Tier-2 (K=4)
        t2_gen_s, t2_prm_s = _run_tier([("deepseek", 1), ("qwen3_8", 1)])
        _, has4, s4, ub4, r4 = _tier_decision(all_cohort_traces, 4)
        print(f"  [{prob.problem_id}] Tier-2 done gen={t2_gen_s:.1f}s prm={t2_prm_s:.2f}s s4={s4:.3f} ub4={ub4:.3f}", flush=True)
        if has4 and s4 >= tau:
            exit_reason, k_used = "T2_ACCEPT", 4
            accepted, corr, conf = True, bool(r4["majority_correct"]), s4
        elif ub4 < tau:
            exit_reason, k_used = "T2_PRUNE_ABSTAIN", 4
            accepted, corr, conf = False, False, s4
        else:
            # Tier-3 (K=8)
            t3_gen_s, t3_prm_s = _run_tier([("deepseek", 2), ("qwen3_8", 2), ("deepseek", 3), ("qwen3_8", 3)])
            _, has8, s8, _, r8 = _tier_decision(all_cohort_traces, 8)
            print(f"  [{prob.problem_id}] Tier-3 done gen={t3_gen_s:.1f}s prm={t3_prm_s:.2f}s s8={s8:.3f}", flush=True)
            k_used = 8
            if has8 and s8 >= tau:
                exit_reason, accepted, corr, conf = "T3_ACCEPT", True, bool(r8["majority_correct"]), s8
            else:
                exit_reason, accepted, corr, conf = "T3_ABSTAIN", False, False, s8

    wall_total_s = round(time.perf_counter() - t_prob_0, 4)
    tot_tok = sum(int(tr["total_tokens"]) for _, tr in all_cohort_traces)

    row = {
        "problem_id": prob.problem_id,
        "question_group_id": prob.question_group_id,
        "source": prob.source,
        "tau": tau,
        "shrink_m": shrink_m,
        "exit_reason": exit_reason,
        "k_used": k_used,
        "accepted": accepted,
        "correct": corr,
        "conf": round(conf, 6),
        "total_tokens": tot_tok,
        "wall_total_s": wall_total_s,
        "t1_gen_s": t1_gen_s,
        "t1_prm_http_s": t1_prm_s,
        "t2_gen_s": t2_gen_s,
        "t2_prm_http_s": t2_prm_s,
        "t3_gen_s": t3_gen_s,
        "t3_prm_http_s": t3_prm_s,
        "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in all_score_rows.values()), 2),
        "retries": retries_total,
    }

    with pool_lock:
        run_p = out_dir / "online_pact_runs.jsonl"
        already = False
        if run_p.exists():
            already = any(
                str(json.loads(l)["problem_id"]) == prob.problem_id
                for l in run_p.read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        if not already:
            with run_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if write_pools:
                pools_dir = out_dir / "pools"
                for coh, tr in all_cohort_traces:
                    mdir = pools_dir / COHORT_TO_MODEL[coh].replace(".", "_")
                    mdir.mkdir(parents=True, exist_ok=True)
                    with (mdir / "traces.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(tr, ensure_ascii=False) + "\n")
                sdir = out_dir / "scores"
                sdir.mkdir(parents=True, exist_ok=True)
                with (sdir / "online_live_s2b_scores.jsonl").open("a", encoding="utf-8") as fh:
                    for sc in all_score_rows.values():
                        fh.write(json.dumps(sc, ensure_ascii=False) + "\n")
    return row


def _run_online_fixedk4_one_problem(
    prob: CareProblem,
    clients: dict[str, Any],
    prm_client: _HttpPrmClient,
    *,
    pool_lock: threading.Lock,
    out_dir: Path,
) -> dict[str, Any]:
    """Execute live parallel Fixed-K4 API + HTTP /score for wall-clock baseline."""
    t0 = time.perf_counter()
    jobs = [("deepseek", 0), ("deepseek", 1), ("qwen3_8", 0), ("qwen3_8", 1)]
    retries_total = 0
    tg0 = time.perf_counter()
    items: list[tuple[str, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [(coh, ex.submit(_generate_clean_trace, prob, COHORT_TO_MODEL[coh], s_idx, clients[coh])) for coh, s_idx in jobs]
        for coh, fut in futs:
            tr, r_cnt = fut.result()
            retries_total += r_cnt
            items.append((coh, tr))
    gen_wall_s = round(time.perf_counter() - tg0, 4)

    sc_map, prm_http_s = _score_live_traces(prob, items, prm_client)
    trs = [tr for _, tr in items]
    ws = [float(sc_map[f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"]["ep1_prob"]) for coh, tr in items]
    res, tpcs4 = compute_tpcs_support(trs, ws, variant="full_tpcs")
    row = {
        "problem_id": prob.problem_id,
        "question_group_id": prob.question_group_id,
        "source": prob.source,
        "k_used": 4,
        "has_answer": res["majority_answer"] is not None,
        "correct": bool(res["majority_answer"] is not None and res["majority_correct"]),
        "tpcs4": round(float(tpcs4), 6),
        "total_tokens": sum(int(tr["total_tokens"]) for tr in trs),
        "wall_total_s": round(time.perf_counter() - t0, 4),
        "gen_wall_s": gen_wall_s,
        "prm_http_s": prm_http_s,
        "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in sc_map.values()), 2),
        "retries": retries_total,
    }
    with pool_lock:
        with (out_dir / "online_fixedk4_runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def _sanitize_pool_file(path: Path) -> int:
    if not path.exists():
        return 0
    kept: dict[tuple[str, int], dict[str, Any]] = {}
    dropped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if _is_valid_trace_record(rec):
            kept[(str(rec["problem_id"]), int(rec["sample_idx"]))] = rec
        else:
            dropped += 1
    if dropped > 0 or len(kept) > 0:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept.values()) + ("\n" if kept else ""), encoding="utf-8")
        tmp.replace(path)
    return len(kept)


def _run_topup_k8(probs: list[CareProblem], out_dir: Path, *, ds_workers: int, jy_workers: int) -> None:
    """Fill missing sample_idx < 4 traces for both DS and Q38, then prepare PRM gzip bundle."""
    for m in (MODEL_DS, MODEL_Q38):
        _sanitize_pool_file(out_dir / "pools" / m.replace(".", "_") / "traces.jsonl")

    def _fill_one(model_name: str, workers: int) -> int:
        expected = len(probs) * 4
        for _pass in range(6):
            clean_n = _sanitize_pool_file(out_dir / "pools" / model_name.replace(".", "_") / "traces.jsonl")
            if clean_n >= expected:
                return clean_n
            try:
                collect_traces(model_name, probs, out_dir, k=4, max_tokens=32768, temperature=0.7, top_p=0.95, max_workers=workers)
            except AllKeysExhaustedError as exc:
                print(f"[topup:{model_name}] key exhaustion: {exc}", flush=True)
                break
            time.sleep(5)
        return _sanitize_pool_file(out_dir / "pools" / model_name.replace(".", "_") / "traces.jsonl")

    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_fill_one, MODEL_DS, ds_workers)
        fb = ex.submit(_fill_one, MODEL_Q38, jy_workers)
        ca, cb = fa.result(), fb.result()
    print(f"[topup-k8] Cleaned pools ready: DS={ca}/{len(probs)*4}, Q38={cb}/{len(probs)*4}", flush=True)
    if ca < len(probs) * 4 or cb < len(probs) * 4:
        raise RuntimeError(f"Incomplete top-up pools: DS={ca}, Q38={cb}")

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_prm_bundle.py"),
            "--problems",
            str(DS_DIR / "problems.jsonl"),
            "--answer-key",
            str(DS_DIR / "answer_key.jsonl"),
            "--pool",
            f"deepseek={out_dir / 'pools' / MODEL_DS.replace('.', '_') / 'traces.jsonl'}",
            "--pool",
            f"qwen3_8={out_dir / 'pools' / MODEL_Q38.replace('.', '_') / 'traces.jsonl'}",
            "--max-k",
            "4",
            "--out-dir",
            str(out_dir),
            "--prefix",
            "blind120",
        ],
        check=True,
    )
    print(f"[topup-k8] Bundle written -> {out_dir / 'blind120_prm_inputs.json.gz'}", flush=True)


def _run_score_missing_s2b(prm_client: _HttpPrmClient, out_dir: Path, *, batch_size: int = 8) -> None:
    """Score remaining top-up traces in blind120_prm_inputs.json.gz via live Colab HTTP /score."""
    gz_path = out_dir / "blind120_prm_inputs.json.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"Missing bundle: {gz_path}")
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    probs_map: dict[str, str] = raw["p"]
    items: list[list[Any]] = raw["i"]

    existing: dict[str, dict[str, Any]] = {}
    for p in (out_dir / "scores" / "online_live_s2b_scores.jsonl", out_dir / "scores" / "blind120_stage2b_scores.jsonl"):
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    rec = json.loads(l)
                    if not rec.get("skipped"):
                        existing[str(rec["trace_key"])] = rec

    missing = [[tk, pid, steps] for tk, pid, steps in items if str(tk) not in existing]
    print(f"[score-missing-s2b] Total bundle items={len(items)}, cached_live={len(existing)}, missing={len(missing)}", flush=True)
    out_dir.joinpath("scores").mkdir(parents=True, exist_ok=True)
    stage2b_path = out_dir / "scores" / "blind120_stage2b_scores.jsonl"

    # Persist all already-cached scores matching bundle first if writing fresh file
    if not stage2b_path.exists() and existing:
        with stage2b_path.open("w", encoding="utf-8") as fh:
            for tk, _, _ in items:
                if str(tk) in existing:
                    fh.write(json.dumps(existing[str(tk)], ensure_ascii=False) + "\n")

    t0 = time.perf_counter()
    for i in range(0, len(missing), batch_size):
        chunk = missing[i : i + batch_size]
        payload = [{"trace_key": tk, "problem": probs_map[pid], "steps": steps, "skip_prm": False} for tk, pid, steps in chunk]
        res_list, http_s = prm_client.score_items(payload)
        with stage2b_path.open("a", encoding="utf-8") as fh:
            for r in res_list:
                existing[str(r["trace_key"])] = r
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[score-missing-s2b] {min(i + batch_size, len(missing))}/{len(missing)} batch_http={http_s:.2f}s elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    final_rows = [existing[str(tk)] for tk, _, _ in items if str(tk) in existing]
    if len(final_rows) != len(items):
        raise RuntimeError(f"Incomplete stage2b scores: {len(final_rows)}/{len(items)}")
    tmp = stage2b_path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")
    tmp.replace(stage2b_path)
    print(f"[score-missing-s2b] COMPLETE: {len(final_rows)}/{len(items)} saved -> {stage2b_path}", flush=True)


def _run_dry_run_mock() -> None:
    """Exercise full online-pact (T1_ACCEPT, T2_PRUNE_ABSTAIN, T2_ACCEPT, T3_ACCEPT) + online-fixedk4 locally."""
    from scripts.colab_l4_prm_service import _ThreadingHTTPServer, _make_handler

    probs = _load_problems(limit=4)

    class _MockClient:
        def __init__(self, cohort: str) -> None:
            self.cohort = cohort

        def complete_messages(self, messages: list[dict[str, str]], *, role: str, **kwargs: Any) -> tuple[str, str, CallRecord]:
            time.sleep(0.01)
            p_txt = messages[0]["content"]
            pid_idx = next(i for i, pr in enumerate(probs) if pr.problem in p_txt)
            ref = probs[pid_idx].reference_answer
            s_idx = int(role.split("_s")[-1])
            # pid 0 -> T1_ACCEPT (s2=0.647>=0.6368)
            # pid 1 -> T2_PRUNE_ABSTAIN (W1(4)=0.12 < 1.731 -> ub4<0.6368)
            # pid 2 -> T2_ACCEPT (T1 MED 0.55 -> s2=0.367<0.6368, T2 HIGH 0.97 -> W1(4)=3.04; use MED2=0.80 at T1 so W1(4)=3.54 -> s4=0.708>=0.6368)
            # pid 3 -> T3_ACCEPT (W1(4)=2.49 -> s4=0.498<0.6368, ub4=0.721>=0.6368 -> escalates K=8)
            if pid_idx == 0:
                ans, tag = ref, "HIGH"
            elif pid_idx == 1:
                ans, tag = (f"99{s_idx}_{self.cohort}" if self.cohort == "deepseek" else f"88{s_idx}_{self.cohort}"), "LOW"
            elif pid_idx == 2:
                ans = ref
                tag = "MED2" if s_idx == 0 else "HIGH"
            else:
                if s_idx == 0:
                    ans, tag = (ref if self.cohort == "deepseek" else "770"), "MED"
                elif s_idx == 1:
                    ans, tag = ref, "HIGH"
                else:
                    ans, tag = ref, "HIGH"
            txt = f"[{tag}] Reasoning step 1 for problem analysis thoroughly completed.\n\nFinal answer: \\boxed{{{ans}}}"
            return txt, "mock reasoning", CallRecord(
                role=role, model=COHORT_TO_MODEL[self.cohort], key_env="MOCK", ok=True, prompt_tokens=100, output_tokens=350, reasoning_tokens=200, total_tokens=450, finish_reason="stop", latency_s=0.01
            )

    def _mock_score(problem: str, steps: list[str], trace_key: str, skip_prm: bool) -> dict[str, Any]:
        joined = "\n".join(steps)
        p = 0.97 if "[HIGH]" in joined else (0.80 if "[MED2]" in joined else (0.55 if "[MED]" in joined else 0.12))
        return {"trace_key": trace_key, "ep1_prob": p, "ep1_margin": 3.0 if p > 0.9 else -2.0, "prm_last": p, "n_steps": len(steps), "n_tokens": 120, "skipped": False, "latency_ms": 1.0}

    handler = _make_handler(health_fn=lambda: {"ok": True, "gpu": "MOCK"}, score_fn=_mock_score, auth_token="mocktok")
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prm_client = _HttpPrmClient(f"http://127.0.0.1:{port}", auth_token="mocktok")
            assert prm_client.check_health()["ok"]
            clients = {"deepseek": _MockClient("deepseek"), "qwen3_8": _MockClient("qwen3_8")}
            lk = threading.Lock()
            pact_rows = [
                _run_online_pact_one_problem(p, clients, prm_client, tau=0.6368, shrink_m=1.0, pool_lock=lk, out_dir=tmp_dir, write_pools=True)
                for p in probs
            ]
            fk4_rows = [_run_online_fixedk4_one_problem(p, clients, prm_client, pool_lock=lk, out_dir=tmp_dir) for p in probs]
            reasons = [r["exit_reason"] for r in pact_rows]
            assert reasons == ["T1_ACCEPT", "T2_PRUNE_ABSTAIN", "T2_ACCEPT", "T3_ACCEPT"], f"Unexpected reasons: {reasons}"
            assert all(r["k_used"] == 4 for r in fk4_rows)
            print(f"[online-router] --dry-run-mock PASSED: reasons={reasons}", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 Live Online PACT Router & K=8 Top-Up Controller.")
    parser.add_argument("--phase", choices=("online-pact", "online-fixedk4", "topup-k8", "score-missing-s2b"), default="online-pact")
    parser.add_argument("--prm-url", default="", help="Remote PRM HTTP base URL (e.g. https://xxx.trycloudflare.com)")
    parser.add_argument("--auth-token", default=os.environ.get("PRM_AUTH_TOKEN", ""))
    parser.add_argument("--tau", type=float, default=0.6368, help="Locked Hard-201 alpha=0.10 operating threshold")
    parser.add_argument("--shrink-m", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0, help="Sequential problem cap (0=all)")
    parser.add_argument("--stratified-limit", type=int, default=0, help="Equal per-band stratified cap across all 3 bands (e.g. 60->20x3)")
    parser.add_argument("--problem-workers", type=int, default=3)
    parser.add_argument("--ds-workers", type=int, default=3)
    parser.add_argument("--jy-workers", type=int, default=3)
    parser.add_argument("--dry-run-mock", action="store_true")
    args = parser.parse_args()

    if args.dry_run_mock:
        _run_dry_run_mock()
        return

    print(f"[online-router] Refreshed HKCU keys: {_REFRESHED}", flush=True)
    if args.phase == "topup-k8":
        probs = _load_problems(limit=args.limit or None)
        _run_topup_k8(probs, P1_DIR, ds_workers=args.ds_workers, jy_workers=args.jy_workers)
        return

    if args.phase == "score-missing-s2b":
        if not args.prm_url:
            raise ValueError("--prm-url is required for score-missing-s2b")
        prm_client = _HttpPrmClient(args.prm_url, auth_token=args.auth_token)
        health = prm_client.check_health()
        print(f"[online-router] PRM /health OK: {json.dumps(health)}", flush=True)
        _run_score_missing_s2b(prm_client, P1_DIR)
        return

    if not args.prm_url:
        raise ValueError("--prm-url is required for online-pact / online-fixedk4")
    prm_client = _HttpPrmClient(args.prm_url, auth_token=args.auth_token)
    health = prm_client.check_health()
    print(f"[online-router] PRM /health OK: {json.dumps(health)}", flush=True)

    clients = {
        "deepseek": CareSSEClient(model=MODEL_DS, timeout=1800.0, socket_timeout_cap=120.0, max_retries_per_call=1),
        "qwen3_8": CareSSEClient(model=MODEL_Q38, timeout=1800.0, socket_timeout_cap=120.0, max_retries_per_call=1),
    }
    pool_lock = threading.Lock()
    P1_DIR.mkdir(parents=True, exist_ok=True)

    if args.phase == "online-pact":
        probs = _load_problems(limit=args.limit or None, stratified_limit=args.stratified_limit)
        done_ids: set[str] = set()
        run_path = P1_DIR / "online_pact_runs.jsonl"
        if run_path.exists():
            done_ids = {str(json.loads(l)["problem_id"]) for l in run_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        todo = [p for p in probs if p.problem_id not in done_ids]
        print(f"[online-pact] Running {len(todo)}/{len(probs)} problems (tau={args.tau}, m={args.shrink_m}, workers={args.problem_workers})", flush=True)
        t_batch_0 = time.perf_counter()
        n_err = 0
        with ThreadPoolExecutor(max_workers=args.problem_workers) as ex:
            fut_map = {
                ex.submit(
                    _run_online_pact_one_problem,
                    p,
                    clients,
                    prm_client,
                    tau=args.tau,
                    shrink_m=args.shrink_m,
                    pool_lock=pool_lock,
                    out_dir=P1_DIR,
                    write_pools=True,
                ): p.problem_id
                for p in todo
            }
            for idx, fut in enumerate(as_completed(fut_map), 1):
                pid = fut_map[fut]
                try:
                    r = fut.result()
                    print(
                        f"[online-pact {idx}/{len(fut_map)}] {r['problem_id']} -> {r['exit_reason']} "
                        f"(K={r['k_used']}, tok={r['total_tokens']}, wall={r['wall_total_s']:.1f}s, acc={r['accepted']}, corr={r['correct']})",
                        flush=True,
                    )
                except Exception as exc:
                    n_err += 1
                    print(f"[online-pact {idx}/{len(fut_map)}] ERROR {pid}: {type(exc).__name__}: {exc}", flush=True)
        print(f"[online-pact] BATCH DONE in {time.perf_counter() - t_batch_0:.1f}s (errors={n_err})", flush=True)
        return

    if args.phase == "online-fixedk4":
        lim = args.limit if (args.limit > 0 or args.stratified_limit > 0) else 30
        probs = _load_problems(limit=lim or None, stratified_limit=args.stratified_limit)
        done_ids = set()
        run_path = P1_DIR / "online_fixedk4_runs.jsonl"
        if run_path.exists():
            done_ids = {str(json.loads(l)["problem_id"]) for l in run_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        todo = [p for p in probs if p.problem_id not in done_ids]
        print(f"[online-fixedk4] Running {len(todo)}/{len(probs)} live parallel K4 baselines (workers={args.problem_workers})...", flush=True)
        n_err = 0
        with ThreadPoolExecutor(max_workers=args.problem_workers) as ex:
            fut_map = {
                ex.submit(_run_online_fixedk4_one_problem, p, clients, prm_client, pool_lock=pool_lock, out_dir=P1_DIR): p.problem_id
                for p in todo
            }
            for idx, fut in enumerate(as_completed(fut_map), 1):
                pid = fut_map[fut]
                try:
                    r = fut.result()
                    print(
                        f"[online-fixedk4 {idx}/{len(fut_map)}] {r['problem_id']} (tok={r['total_tokens']}, wall={r['wall_total_s']:.1f}s, corr={r['correct']})",
                        flush=True,
                    )
                except Exception as exc:
                    n_err += 1
                    print(f"[online-fixedk4 {idx}/{len(fut_map)}] ERROR {pid}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
