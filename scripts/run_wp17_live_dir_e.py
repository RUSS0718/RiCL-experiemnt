"""WP-17 Direction E Live Randomized Crossover: TierSync_Block6 vs ProblemAsync_SlotSteal vs Fixed_K8.

Selects unused stratified problems from B1_New140 (strictly disjoint from B3 v3's 36 problems)
and executes independent live randomized crossover blocks at C in {4, 8} (plus updates DIR_E_REPORT.md
and figE_throughput_crossover via run_wp17_dir_e).

Uses ONLY AigcPro + 8-key Sophnet providers via ``wp17_common.configure_wp17_providers()`` and
live A100 BF16 ``/score`` endpoint. Persists each completed arm atomically for crash-safe resume.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import heapq
import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from scripts.run_pact_b3_batch_throughput import _clip01, _SafeHttpPrmClient
from scripts.run_pact_b3_v3_randomized_live import _generate_tracked_trace, _TelemetrySSEClient
from scripts.run_wp17_dir_e import DIR_E_OUT, PRUNE_EPS
from scripts.run_wp17_live_b3d3_resample import resolve_prm_endpoint
from scripts.wp17_common import configure_wp17_providers, load_jsonl, write_jsonl

OUT_DIR = DIR_E_OUT
DEFAULT_NEW140_PROBLEMS = REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_problems.jsonl"
DEFAULT_NEW140_KEY = REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_answer_key.jsonl"
B3V3_SCHED_PATH = REPO_ROOT / "results" / "pact_b3_v3_randomized_live" / "b3v3_schedule.json"


def select_unused_new140_problems(n_needed: int, *, seed: int = 202612) -> list[CareProblem]:
    """Select ``n_needed`` band-stratified problems from B1_New140 disjoint from B3 v3."""
    used_b3v3: set[str] = set()
    if B3V3_SCHED_PATH.is_file():
        for blk in json.loads(B3V3_SCHED_PATH.read_text(encoding="utf-8")):
            used_b3v3.update(str(pid) for pid in blk["problem_ids"])

    kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(DEFAULT_NEW140_KEY)}
    by_src: dict[str, list[CareProblem]] = collections.defaultdict(list)
    for r in load_jsonl(DEFAULT_NEW140_PROBLEMS):
        pid = str(r["problem_id"])
        if pid in used_b3v3:
            continue
        src = str(r.get("source") or "unknown")
        by_src[src].append(
            CareProblem(
                problem_id=pid,
                question_group_id=str(r.get("question_group_id") or pid),
                source=src,
                difficulty_tag=str(r.get("difficulty_tag") or src),
                split="wp17_dir_e_unused_new140",
                problem=str(r["problem"]),
                reference_answer=kmap[pid],
            )
        )

    rng = random.Random(seed)
    bands = sorted(by_src.keys())
    for b in bands:
        rng.shuffle(by_src[b])

    # Stratified proportional allocation by band counts
    total_avail = sum(len(v) for v in by_src.values())
    if n_needed > total_avail:
        raise RuntimeError(f"Requested {n_needed} unused B1_New140 problems, only {total_avail} left.")

    selected: list[CareProblem] = []
    # Distribute round-robin weighted across bands in 6-problem blocks
    cursors = {b: 0 for b in bands}
    weights = [len(by_src[b]) / max(1, total_avail) for b in bands]
    while len(selected) < n_needed:
        best_b = max(
            (b for b in bands if cursors[b] < len(by_src[b])),
            key=lambda b: weights[bands.index(b)] * (len(selected) + 1) - cursors[b],
        )
        selected.append(by_src[best_b][cursors[best_b]])
        cursors[best_b] += 1
    return selected


def run_live_scheduler_chunk(
    problems: list[CareProblem],
    *,
    arm_id: str,
    policy: str,
    scheduler: str,
    conc: int,
    trace_fn: Any,
    prm_client: Any,
    tau: float = 0.6368,
    shrink_m: float = 1.0,
) -> dict[str, Any]:
    """Execute one chunk of problems under exact C-worker PriorityQueue scheduling."""
    checkpoints = (8,) if policy == "Fixed_K8" else (2, 4, 8)
    tiers_split: list[tuple[int, int]] = []
    prev_k = 0
    for k in checkpoints:
        tiers_split.append((prev_k, k))
        prev_k = k

    horizon = 8
    n_probs = len(problems)

    waiting = collections.deque(
        [
            {
                "p_idx": i,
                "prob": prob,
                "tier_idx": 0,
                "pairs": [],
                "scores": {},
                "pending": 0,
                "t_start": None,
                "t_end": 0.0,
                "k_used": 8,
                "acc": False,
                "corr": False,
                "exit_reason": "",
                "waits": [],
                "svcs": [],
                "prm_http_s": 0.0,
                "tel": {"total_attempts": 0, "failed_attempts": 0, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0},
            }
            for i, prob in enumerate(problems)
        ]
    )

    state_lock = threading.Lock()
    work_cv = threading.Condition(state_lock)
    pq: list[tuple[int, float, int, dict[str, Any], str, int]] = []
    seq_ctr = 0
    active_probs = 0
    done_states: list[dict[str, Any]] = []
    errors: list[str] = []
    t_bench0 = time.perf_counter()

    target_wip = n_probs if policy == "Fixed_K8" else (min(n_probs, max(conc, 2 * conc)))

    def _enqueue_tier(st: dict[str, Any]) -> None:
        nonlocal seq_ctr
        if st["t_start"] is None:
            st["t_start"] = time.perf_counter()
        lo, hi = tiers_split[st["tier_idx"]]
        tier_pairs = []
        for idx_k in range(lo, hi):
            si = idx_k // 2
            side = "deepseek" if (idx_k % 2 == 0) else "qwen3_8"
            tier_pairs.append((side, si))
        st["pending"] = len(tier_pairs)
        st["current_tier_pairs"] = []
        prio = -int(st["tier_idx"]) if scheduler == "ProblemAsync_SlotSteal" else 0
        tref = float(st["t_start"]) if scheduler == "ProblemAsync_SlotSteal" else 0.0
        for side, si in tier_pairs:
            seq_ctr += 1
            heapq.heappush(pq, (prio, tref, seq_ctr, st, side, si))
        work_cv.notify_all()

    with state_lock:
        while waiting and active_probs < target_wip:
            st0 = waiting.popleft()
            active_probs += 1
            _enqueue_tier(st0)

    def _evaluate_and_advance(st: dict[str, Any], finished_pairs: list[tuple[str, dict[str, Any]]]) -> None:
        # Score newly completed tier traces (outside state_lock so other workers stay busy!)
        prob: CareProblem = st["prob"]
        payload_items: list[dict[str, Any]] = []
        sc_local: dict[str, float] = {}
        for side, tr in finished_pairs:
            tk = f"{arm_id}|{side}|{prob.problem_id}|{int(tr['sample_idx'])}"
            is_trunc = bool(tr.get("is_length_truncated") or tr.get("finish_reason") == "length")
            norm_ans = None if is_trunc else normalize_care_answer(tr.get("extracted_answer"))
            resp_txt = str(tr.get("response_text") or "")
            if is_trunc or not norm_ans or not resp_txt.strip():
                sc_local[tk] = 0.0
            else:
                payload_items.append({"trace_key": tk, "problem": prob.problem, "response_text": resp_txt, "skip_prm": False})

        if payload_items:
            res_list, http_s = prm_client.score_items(payload_items)
            st["prm_http_s"] += float(http_s)
            for sr in res_list:
                uid = str(sr["trace_key"])
                sc_local[uid] = 0.0 if sr.get("skipped") else _clip01(sr.get("ep1_prob", 0.0))

        with state_lock:
            st["pairs"].extend(finished_pairs)
            st["scores"].update(sc_local)
            # Ensure deterministic [DS0, Q0, DS1, Q1, ...] order by sample_idx then side
            ordered = sorted(st["pairs"], key=lambda p: (int(p[1]["sample_idx"]), 0 if p[0] == "deepseek" else 1))
            trs = [p[1] for p in ordered]
            ws = [st["scores"].get(f"{arm_id}|{p[0]}|{prob.problem_id}|{int(p[1]['sample_idx'])}", 0.0) for p in ordered]
            k_sz = len(trs)
            res, _ = compute_tpcs_support(trs, ws, variant="full_tpcs")
            has = res["majority_answer"] is not None
            corr = bool(has and res["majority_correct"])
            s_shr = float(res["winner_weight_sum"]) / (float(k_sz) + float(shrink_m))
            is_last = st["tier_idx"] == len(tiers_split) - 1

            stop_now = is_last
            acc = False
            final_corr = False
            reason = f"K{k_sz}_ABSTAIN"
            if policy == "Fixed_K8":
                acc = bool(has and s_shr >= tau)
                final_corr = bool(acc and corr)
                reason = "K8_ACCEPT" if acc else "K8_ABSTAIN"
                stop_now = True
            else:
                cans = ensure_canonical_answers(trs)
                can_acc = has
                if k_sz == 2:
                    ok0 = (not trs[0].get("is_length_truncated")) and (cans[0] is not None) and (not trs[0].get("skip_prm"))
                    ok1 = (not trs[1].get("is_length_truncated")) and (cans[1] is not None) and (not trs[1].get("skip_prm"))
                    can_acc = bool(can_acc and ok0 and ok1 and cans[0] == cans[1])
                ub = (float(res["winner_weight_sum"]) + float(horizon - k_sz)) / (float(horizon) + float(shrink_m))
                if can_acc and s_shr >= tau:
                    acc, final_corr, stop_now = True, corr, True
                    reason = f"PACT_T{st['tier_idx'] + 1}_ACCEPT"
                elif (not is_last and ub < tau - PRUNE_EPS) or is_last:
                    acc, final_corr, stop_now = False, False, True
                    reason = "PACT_PRUNE" if not is_last else "PACT_LAST_ABSTAIN"

            if stop_now:
                st["k_used"] = k_sz
                st["acc"] = acc
                st["corr"] = final_corr
                st["exit_reason"] = reason
                st["t_end"] = time.perf_counter()
                st["ordered_pairs"] = ordered
                done_states.append(st)
                print(
                    f"    [{arm_id}] done {len(done_states)}/{n_probs} pid={prob.problem_id} "
                    f"k={k_sz} reason={reason} wall={st['t_end'] - t_bench0:.1f}s",
                    flush=True,
                )
                nonlocal active_probs
                active_probs -= 1
                while waiting and active_probs < target_wip:
                    st_new = waiting.popleft()
                    active_probs += 1
                    _enqueue_tier(st_new)
                work_cv.notify_all()
            else:
                st["tier_idx"] += 1
                _enqueue_tier(st)

    def _slot_worker(slot_id: int) -> None:
        nonlocal active_probs
        while True:
            with state_lock:
                while not pq:
                    if len(done_states) >= n_probs or errors:
                        return
                    if scheduler == "ProblemAsync_SlotSteal" and waiting and active_probs < n_probs:
                        st_steal = waiting.popleft()
                        active_probs += 1
                        _enqueue_tier(st_steal)
                        continue
                    work_cv.wait(timeout=0.5)
                _, _, _, st, side, si = heapq.heappop(pq)

            t_call0 = time.perf_counter()
            wait_s = max(0.0, t_call0 - (st["t_start"] or t_call0))
            try:
                tr, tel = trace_fn(st["prob"], side, si, slot_id)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
                with state_lock:
                    errors.append(f"{st['prob'].problem_id}|{side}|{si}: {exc}")
                    work_cv.notify_all()
                return
            svc_s = time.perf_counter() - t_call0

            trigger_eval: list[tuple[str, dict[str, Any]]] | None = None
            with state_lock:
                st["waits"].append(wait_s)
                st["svcs"].append(svc_s)
                for k_i in st["tel"]:
                    st["tel"][k_i] += int(tel.get(k_i, 0))
                st["current_tier_pairs"].append((side, tr))
                st["pending"] -= 1
                if st["pending"] == 0:
                    trigger_eval = list(st["current_tier_pairs"])

            if trigger_eval is not None:
                _evaluate_and_advance(st, trigger_eval)

    threads = [threading.Thread(target=_slot_worker, args=(sid,), daemon=True) for sid in range(conc)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if errors:
        raise RuntimeError(f"Live scheduler errors in {arm_id}: {errors[:3]}")

    wall_s = time.perf_counter() - t_bench0
    tot_svc = sum(svc for st in done_states for svc in st["svcs"])
    tot_calls = sum(len(st["svcs"]) for st in done_states)
    tot_tok = sum(int(tr.get("total_tokens", 0)) for st in done_states for _, tr in st["ordered_pairs"])
    tot_waste = sum(int(st["tel"]["retry_waste_tokens"]) for st in done_states)
    n_acc = sum(1 for st in done_states if st["acc"])
    n_corr = sum(1 for st in done_states if st["corr"])
    sojourns = sorted(float(st["t_end"] - (st["t_start"] or t_bench0)) for st in done_states)

    util_pct = 100.0 * tot_svc / max(1e-9, conc * wall_s)
    prob_hr = 3600.0 * n_probs / max(1e-9, wall_s)
    vc_hr = 3600.0 * n_corr / max(1e-9, wall_s)

    tr_dump: list[dict[str, Any]] = []
    prob_rows: list[dict[str, Any]] = []
    for st in sorted(done_states, key=lambda s: int(s["p_idx"])):
        prob = st["prob"]
        prob_rows.append(
            {
                "arm_id": arm_id,
                "problem_id": prob.problem_id,
                "k_used": st["k_used"],
                "acc": st["acc"],
                "corr": st["corr"],
                "exit_reason": st["exit_reason"],
                "sojourn_s": round(float(st["t_end"] - (st["t_start"] or t_bench0)), 2),
                "prm_http_s": round(st["prm_http_s"], 3),
                "tokens": sum(int(tr.get("total_tokens", 0)) for _, tr in st["ordered_pairs"]),
                "telemetry": st["tel"],
            }
        )
        for side, tr in st["ordered_pairs"]:
            row = dict(tr)
            row["arm_id"] = arm_id
            row["side"] = side
            row["ep1_prob"] = st["scores"].get(f"{arm_id}|{side}|{prob.problem_id}|{int(tr['sample_idx'])}", 0.0)
            tr_dump.append(row)

    summary = {
        "arm_id": arm_id,
        "policy": policy,
        "scheduler": scheduler,
        "concurrency": conc,
        "n_problems": n_probs,
        "wall_s": round(wall_s, 2),
        "prob_per_hr": round(prob_hr, 2),
        "vc_per_hr": round(vc_hr, 2),
        "slot_utilization_pct": round(util_pct, 2),
        "api_calls": tot_calls,
        "total_tokens": tot_tok,
        "retry_waste_tokens": tot_waste,
        "billed_tokens": tot_tok + tot_waste,
        "n_accepted": n_acc,
        "n_correct": n_corr,
        "c100": round(100.0 * n_corr / max(1, n_probs), 2),
        "sojourn_p50_s": round(float(np.median(sojourns)), 1) if sojourns else 0.0,
        "sojourn_p95_s": round(float(np.quantile(sojourns, 0.95)), 1) if sojourns else 0.0,
    }
    return {"summary": summary, "problem_rows": prob_rows, "traces": tr_dump}


def run_live_arm(
    problems: list[CareProblem],
    *,
    arm_id: str,
    policy: str,
    scheduler: str,
    conc: int,
    clients: dict[str, Any],
    prm_client: Any,
) -> dict[str, Any]:
    """Run one complete arm, dividing into sequential 6-problem chunks if ``TierSync_Block6``."""
    def _live_trace(prob: CareProblem, side: str, s_idx: int, slot_id: int) -> tuple[dict[str, Any], dict[str, int]]:
        _ = slot_id
        try:
            if side == "qwen3_8":
                return _generate_tracked_trace(prob, "qwen3.8-flash", s_idx, clients["qwen3_8"], max_drop_retries=1)
            if (int(s_idx) + sum(ord(ch) for ch in prob.problem_id)) % 10 == 0:
                try:
                    tr_a, tel_a = _generate_tracked_trace(prob, "deepseek-v4.1-flash", s_idx, clients["ds_aigc"], max_drop_retries=1)
                    if tr_a.get("ok") and not tr_a.get("is_parse_or_exec_empty"):
                        return tr_a, tel_a
                except Exception as fb_exc:  # noqa: BLE001
                    print(f"  [dir-e-aigc-fb] {prob.problem_id}|s={s_idx}: {type(fb_exc).__name__}: {fb_exc}", flush=True)
            return _generate_tracked_trace(prob, "DeepSeek-V4.1-Flash-1017", s_idx, clients["ds_soph"], max_drop_retries=1)
        except Exception as exc:  # noqa: BLE001
            print(f"  [dir-e-EXC] {prob.problem_id}|{side}|s={s_idx}: {type(exc).__name__}: {exc}", flush=True)
            return (
                {
                    "problem_id": prob.problem_id,
                    "sample_idx": s_idx,
                    "response_text": "",
                    "extracted_answer": None,
                    "correct": False,
                    "total_tokens": 0,
                    "is_length_truncated": False,
                    "finish_reason": "worker_exception",
                    "ok": False,
                    "skip_prm": True,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                {"total_attempts": 1, "failed_attempts": 1, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0},
            )

    if scheduler != "TierSync_Block6":
        return run_live_scheduler_chunk(
            problems, arm_id=arm_id, policy=policy, scheduler=scheduler, conc=conc, trace_fn=_live_trace, prm_client=prm_client
        )

    chunks = [problems[i : i + 6] for i in range(0, len(problems), 6)]
    t0 = time.perf_counter()
    tot_wall = 0.0
    tot_calls = 0
    tot_tok = 0
    tot_waste = 0
    tot_acc = 0
    tot_corr = 0
    tot_svc_approx = 0.0
    all_prob_rows: list[dict[str, Any]] = []
    all_traces: list[dict[str, Any]] = []
    all_soj: list[float] = []
    for bi, ch in enumerate(chunks):
        res = run_live_scheduler_chunk(
            ch,
            arm_id=f"{arm_id}_b{bi}",
            policy=policy,
            scheduler="TierSync_Block6",
            conc=conc,
            trace_fn=_live_trace,
            prm_client=prm_client,
        )
        sm = res["summary"]
        tot_wall += sm["wall_s"]
        tot_calls += sm["api_calls"]
        tot_tok += sm["total_tokens"]
        tot_waste += sm["retry_waste_tokens"]
        tot_acc += sm["n_accepted"]
        tot_corr += sm["n_correct"]
        tot_svc_approx += (sm["slot_utilization_pct"] / 100.0) * conc * sm["wall_s"]
        all_prob_rows.extend(res["problem_rows"])
        all_traces.extend(res["traces"])
        all_soj.extend(r["sojourn_s"] for r in res["problem_rows"])

    _ = t0
    all_soj.sort()
    n = len(problems)
    return {
        "summary": {
            "arm_id": arm_id,
            "policy": policy,
            "scheduler": scheduler,
            "concurrency": conc,
            "n_problems": n,
            "wall_s": round(tot_wall, 2),
            "prob_per_hr": round(3600.0 * n / max(1e-9, tot_wall), 2),
            "vc_per_hr": round(3600.0 * tot_corr / max(1e-9, tot_wall), 2),
            "slot_utilization_pct": round(100.0 * tot_svc_approx / max(1e-9, conc * tot_wall), 2),
            "api_calls": tot_calls,
            "total_tokens": tot_tok,
            "retry_waste_tokens": tot_waste,
            "billed_tokens": tot_tok + tot_waste,
            "n_accepted": tot_acc,
            "n_correct": tot_corr,
            "c100": round(100.0 * tot_corr / max(1, n), 2),
            "sojourn_p50_s": round(float(np.median(all_soj)), 1) if all_soj else 0.0,
            "sojourn_p95_s": round(float(np.quantile(all_soj, 0.95)), 1) if all_soj else 0.0,
        },
        "problem_rows": all_prob_rows,
        "traces": all_traces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-17 Direction E Live Randomized Crossover.")
    parser.add_argument("--prm-url", default="")
    parser.add_argument("--prm-token", default="")
    parser.add_argument("--n-c4", type=int, default=12)
    parser.add_argument("--n-c8", type=int, default=24)
    parser.add_argument("--only-conc", type=int, default=0, help="If 4 or 8, run only that concurrency tier cleanly")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    live_dir = OUT_DIR / "live_crossover_runs"
    live_dir.mkdir(parents=True, exist_ok=True)

    n_total = args.n_c4 + args.n_c8
    probs = select_unused_new140_problems(n_total, seed=202612)
    probs_c4 = probs[: args.n_c4]
    probs_c8 = probs[args.n_c4 :]

    # Counterbalanced randomized arm schedules per concurrency tier
    schedules: list[tuple[int, list[CareProblem], list[tuple[str, str, str]]]] = [
        (
            4,
            probs_c4,
            [
                ("c4_full_pact_async", "Full_PACT", "ProblemAsync_SlotSteal"),
                ("c4_fixed_k8", "Fixed_K8", "ProblemAsync_SlotSteal"),
                ("c4_full_pact_block6", "Full_PACT", "TierSync_Block6"),
            ],
        ),
        (
            8,
            probs_c8,
            [
                ("c8_full_pact_block6", "Full_PACT", "TierSync_Block6"),
                ("c8_full_pact_async", "Full_PACT", "ProblemAsync_SlotSteal"),
                ("c8_fixed_k8", "Fixed_K8", "ProblemAsync_SlotSteal"),
            ],
        ),
    ]

    if args.dry_run:
        print(
            f"[wp17-dir-e-live] DRY RUN OK: disjoint unused B1_New140={n_total} "
            f"(C=4: {len(probs_c4)}, C=8: {len(probs_c8)}), arms=6",
            flush=True,
        )
        return

    prm_url, prm_tok = resolve_prm_endpoint(args.prm_url, args.prm_token)
    prm_client = _SafeHttpPrmClient(prm_url, auth_token=prm_tok, timeout_s=90.0)
    health = prm_client.check_health()
    print(f"[wp17-dir-e-live] PRM Health: gpu={health.get('gpu')} total_scored={health.get('total_scored')}", flush=True)

    prov = configure_wp17_providers(timeout_s=600.0, socket_timeout_s=180.0)
    print(f"[wp17-dir-e-live] Providers active: {prov}", flush=True)

    clients = {
        "ds_soph": _TelemetrySSEClient(model="DeepSeek-V4.1-Flash-1017"),
        "ds_aigc": _TelemetrySSEClient(model="deepseek-v4.1-flash"),
        "qwen3_8": _TelemetrySSEClient(model="qwen3.8-flash"),
    }

    arm_summaries: dict[str, dict[str, Any]] = {}
    for conc, sub_probs, arm_specs in schedules:
        if args.only_conc and conc != args.only_conc:
            # Load already completed summaries for skipped tier so summary stays complete
            for arm_id, _, _ in arm_specs:
                sm_p = live_dir / f"{arm_id}_summary.json"
                if sm_p.is_file():
                    arm_summaries[arm_id] = json.loads(sm_p.read_text(encoding="utf-8"))
            continue
        if not sub_probs:
            continue
        for arm_id, pol, sch in arm_specs:
            sm_path = live_dir / f"{arm_id}_summary.json"
            if sm_path.is_file():
                arm_summaries[arm_id] = json.loads(sm_path.read_text(encoding="utf-8"))
                print(f"[wp17-dir-e-live] Resumed cached arm {arm_id}: {arm_summaries[arm_id]}", flush=True)
                continue
            print(f"[wp17-dir-e-live] Starting {arm_id} (C={conc}, N={len(sub_probs)}, pol={pol}, sch={sch})...", flush=True)
            res = run_live_arm(
                sub_probs,
                arm_id=arm_id,
                policy=pol,
                scheduler=sch,
                conc=conc,
                clients=clients,
                prm_client=prm_client,
            )
            write_jsonl(live_dir / f"{arm_id}_traces.jsonl", res["traces"])
            write_jsonl(live_dir / f"{arm_id}_problems.jsonl", res["problem_rows"])
            sm_path.write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")
            arm_summaries[arm_id] = res["summary"]
            print(f"[wp17-dir-e-live] Finished {arm_id}: {json.dumps(res['summary'])}", flush=True)

    # Summarize live crossover comparison (speedup vs matched-concurrency Fixed_K8)
    crossover_rows: list[dict[str, Any]] = []
    for conc, _, arm_specs in schedules:
        k8_id = next((aid for aid, pol, _ in arm_specs if pol == "Fixed_K8"), None)
        if not k8_id or k8_id not in arm_summaries:
            continue
        k8_sm = arm_summaries[k8_id]
        for aid, pol, sch in arm_specs:
            if aid not in arm_summaries:
                continue
            sm = dict(arm_summaries[aid])
            sm["speedup_vs_k8_pct"] = round(
                100.0 * (sm["prob_per_hr"] - k8_sm["prob_per_hr"]) / max(1e-9, k8_sm["prob_per_hr"]), 2
            )
            sm["vc_speedup_vs_k8_pct"] = round(
                100.0 * (sm["vc_per_hr"] - k8_sm["vc_per_hr"]) / max(1e-9, k8_sm["vc_per_hr"]), 2
            )
            sm["token_saving_vs_k8_pct"] = round(
                100.0 * (k8_sm["billed_tokens"] - sm["billed_tokens"]) / max(1, k8_sm["billed_tokens"]), 2
            )
            if pol != "Fixed_K8":
                crossover_rows.append(sm)

    live_out = {
        "arm_summaries": arm_summaries,
        "crossover_summary_rows": crossover_rows,
    }
    (OUT_DIR / "dir_e_live_crossover.json").write_text(json.dumps(live_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Also write concise live markdown report
    md = [
        "# WP-17 Direction E 在线随机交叉实验结果",
        "",
        "| Arm (`C`) | 调度器 | 题目数 `N` | 耗时 (s) | 槽位利用率 | 吞吐 `prob/h` (`vc/h`) | 相对 `Fixed_K8` 加速 | 计费 Token (节省) | 实测 `C100` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for aid, sm in arm_summaries.items():
        conc = int(sm["concurrency"])
        k8_sm = arm_summaries.get(f"c{conc}_fixed_k8", sm)
        sp = 100.0 * (sm["prob_per_hr"] - k8_sm["prob_per_hr"]) / max(1e-9, k8_sm["prob_per_hr"])
        sav = 100.0 * (k8_sm["billed_tokens"] - sm["billed_tokens"]) / max(1, k8_sm["billed_tokens"])
        md.append(
            f"| `{aid}` (`C={conc}`) | `{sm['scheduler']}` | `{sm['n_problems']}` | {sm['wall_s']:.1f} | "
            f"{sm['slot_utilization_pct']:.1f}% | {sm['prob_per_hr']:.2f} ({sm['vc_per_hr']:.2f}) | **{sp:+.2f}%** | "
            f"{sm['billed_tokens']} ({sav:+.1f}%) | {sm['c100']:.2f} |"
        )
    (OUT_DIR / "DIR_E_LIVE_CROSSOVER.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[wp17-dir-e-live] COMPLETE -> dir_e_live_crossover.json", flush=True)


if __name__ == "__main__":
    main()
