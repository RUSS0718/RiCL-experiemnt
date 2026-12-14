"""Live Online Randomized Modern Adaptive Stopping Arms (ReASC_LTT & DualThr_LTT) for B3 v3.

Runs the two strongest modern adaptive baselines (``reasc_ltt`` and ``dualthr_ltt``)
live over the exact persisted ``b3v3_schedule.json`` (same 36 fresh B1_New140 problems,
same C in {4, 8} concurrency blocks, same locked threshold tau=0.6368, shrink_m=1.0),
then renders the unified 5-arm B3 v3 report alongside ``exact_stop``, ``full_pact``, and ``fixed_k8``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import hashlib
import json
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.motivation_v4.client import CallRecord
from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from scripts.run_pact_b3_batch_throughput import _clip01, _SafeHttpPrmClient, _SlotController
from scripts.run_pact_b3_v3_randomized_live import (
    DEFAULT_NEW140_KEY,
    DEFAULT_NEW140_PROBLEMS,
    OUT_DIR,
    WP16_LOCK_PATH,
    _aggregate_arm_rows,
    _configure_live_providers,
    _generate_tracked_trace,
    _load_b3v3_problems,
    _provider_stats_from_pairs,
    _TelemetrySSEClient,
)
from scripts.run_pact_p1_online_router import (
    COHORT_TO_MODEL,
    MODEL_DS,
    MODEL_Q38,
    _HttpPrmClient,
    _score_live_traces,
)
from scripts.run_pact_upgrade_suite import _load_jsonl
from scripts.wp16_evaluators import eval_modern_baselines_paths

MODERN_ARMS: tuple[str, str] = ("reasc_ltt", "dualthr_ltt")
ALL_FIVE_ARMS: tuple[str, ...] = ("exact_stop", "full_pact", "reasc_ltt", "dualthr_ltt", "fixed_k8")


def _build_modern_block_schedule(schedule_path: Path) -> list[dict[str, Any]]:
    """Pair modern arms in alternating time order over the exact B3 v3 problem/concurrency blocks."""
    base_blocks = json.loads(schedule_path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for blk in base_blocks:
        b_idx = int(blk["block_idx"])
        order = ["reasc_ltt", "dualthr_ltt"] if b_idx % 2 == 0 else ["dualthr_ltt", "reasc_ltt"]
        out.append(
            {
                "block_idx": b_idx,
                "concurrency": int(blk["concurrency"]),
                "problem_workers": int(blk["problem_workers"]),
                "problem_ids": list(blk["problem_ids"]),
                "arm_order": order,
            }
        )
    return out


def _run_modern_arm_on_block(
    arm: str,
    probs: list[CareProblem],
    clients: dict[str, Any],
    prm_client: _HttpPrmClient,
    *,
    block_idx: int,
    tau: float,
    shrink_m: float,
    concurrency: int,
    problem_workers: int,
    reas_thresh: float = 0.72,
    dual_tau_lo: float = 0.30,
) -> dict[str, Any]:
    """Execute ``reasc_ltt`` or ``dualthr_ltt`` online over 2->4->8 in a bounded concurrency pool."""
    if arm not in MODERN_ARMS:
        raise ValueError(f"Unsupported modern arm: {arm}")
    slots = _SlotController(concurrency)
    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    traces_dump: list[dict[str, Any]] = []
    dump_lock = threading.Lock()
    tier_jobs: tuple[list[tuple[str, int]], ...] = (
        [("deepseek", 0), ("qwen3_8", 0)],
        [("deepseek", 1), ("qwen3_8", 1)],
        [("deepseek", 2), ("qwen3_8", 2), ("deepseek", 3), ("qwen3_8", 3)],
    )

    def _one_prob(prob: CareProblem) -> dict[str, Any]:
        tp0 = time.perf_counter()
        t_rel_start = round(tp0 - t_start, 4)
        all_pairs: list[tuple[str, dict[str, Any]]] = []
        all_scores: dict[str, dict[str, Any]] = {}
        waits: list[float] = []
        svcs: list[float] = []
        agg_tel = {"total_attempts": 0, "failed_attempts": 0, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0}
        tier_prm_http = 0.0
        t1_wall_s = 0.0
        exit_reason = ""
        accepted = False
        correct = False
        k_used = 0
        final_conf = 0.0
        final_answer: str | None = None

        def _exec_tier(jobs: list[tuple[str, int]]) -> float:
            nonlocal tier_prm_http
            tier_pairs: list[tuple[str, dict[str, Any]]] = []
            with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                futs = [
                    (
                        coh,
                        ex.submit(
                            slots.run_in_slot,
                            lambda c=coh, si=s_idx: _generate_tracked_trace(
                                prob, COHORT_TO_MODEL[c], si, clients[c], max_drop_retries=1
                            ),
                        ),
                    )
                    for coh, s_idx in jobs
                ]
                for coh, fut in futs:
                    (tr, tinfo), ws, ss, _, _ = fut.result()
                    for k_i in agg_tel:
                        agg_tel[k_i] += int(tinfo.get(k_i, 0))
                    waits.append(ws)
                    svcs.append(ss)
                    tier_pairs.append((coh, tr))
            sc_map, p_http = _score_live_traces(prob, tier_pairs, prm_client)
            tier_prm_http += p_http
            all_pairs.extend(tier_pairs)
            all_scores.update(sc_map)
            return round(time.perf_counter() - tp0, 4)

        try:
            for t_idx, jobs in enumerate(tier_jobs):
                el = _exec_tier(jobs)
                if t_idx == 0:
                    t1_wall_s = el
                trs = [tr for _, tr in all_pairs]
                ws = [
                    0.0
                    if all_scores.get(f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}", {}).get("skipped")
                    else _clip01(all_scores[f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"]["ep1_prob"])
                    for coh, tr in all_pairs
                ]
                res, _ = compute_tpcs_support(trs, ws, variant="full_tpcs")
                k_cur = len(trs)
                s_shr = float(res["winner_weight_sum"]) / (float(k_cur) + float(shrink_m))
                has = res["majority_answer"] is not None
                corr = bool(has and res["majority_correct"])
                is_last = t_idx == len(tier_jobs) - 1

                if arm == "reasc_ltt":
                    cans = ensure_canonical_answers(trs)
                    w_by_c: dict[str, float] = {}
                    w_tot = 0.0
                    for tr_i, c_i, w_i in zip(trs, cans, ws, strict=True):
                        sk = all_scores.get(f"{'deepseek' if tr_i['model'] == MODEL_DS else 'qwen3_8'}|{prob.problem_id}|{int(tr_i['sample_idx'])}", {}).get("skipped")
                        if (not tr_i.get("is_length_truncated")) and (c_i is not None) and (not sk):
                            w_by_c[c_i] = w_by_c.get(c_i, 0.0) + w_i
                            w_tot += w_i
                    lead_w = max(w_by_c.values(), default=0.0)
                    conc = lead_w / max(1.0, w_tot + 0.5)
                    mean_win = lead_w / max(1, sum(1 for c_i in cans if c_i is not None))
                    stopped = is_last or (has and min(conc, mean_win) >= reas_thresh and s_shr >= 0.40)
                    if stopped:
                        k_used = k_cur
                        final_conf = s_shr
                        accepted = bool(has and s_shr >= tau)
                        correct = bool(accepted and corr)
                        final_answer = res["majority_answer"] if accepted else None
                        exit_reason = f"REASC_T{t_idx + 1}_{'ACCEPT' if accepted else 'ABSTAIN'}"
                        break
                else:
                    # Dual-Threshold heuristic stopping: early accept >= tau, early exit < dual_tau_lo
                    if has and s_shr >= tau:
                        k_used = k_cur
                        final_conf = s_shr
                        accepted = True
                        correct = corr
                        final_answer = res["majority_answer"]
                        exit_reason = f"DUALTHR_T{t_idx + 1}_ACCEPT"
                        break
                    if (not is_last) and (s_shr < dual_tau_lo):
                        k_used = k_cur
                        final_conf = s_shr
                        accepted = False
                        correct = False
                        final_answer = None
                        exit_reason = f"DUALTHR_T{t_idx + 1}_EARLY_ABSTAIN"
                        break
                    if is_last:
                        k_used = k_cur
                        final_conf = s_shr
                        accepted = False
                        correct = False
                        final_answer = None
                        exit_reason = "DUALTHR_T3_ABSTAIN"
                        break
        except Exception as exc:  # noqa: BLE001
            tp_end = time.perf_counter()
            print(f"    [ERROR b={block_idx} {arm} {prob.problem_id}] {exc!r}", flush=True)
            final_tok = sum(int(tr.get("total_tokens", 0)) for _, tr in all_pairs)
            return {
                "block_idx": block_idx,
                "concurrency": concurrency,
                "arm": arm,
                "problem_id": prob.problem_id,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "tau": tau,
                "shrink_m": shrink_m,
                "exit_reason": f"ERROR:{type(exc).__name__}",
                "error": repr(exc),
                "k_used": len(all_pairs),
                "accepted": False,
                "correct": False,
                "raw_correct": False,
                "final_answer": None,
                "conf": 0.0,
                "total_tokens": final_tok,
                "retry_waste_tokens": agg_tel["retry_waste_tokens"],
                "billed_total_tokens": final_tok + agg_tel["retry_waste_tokens"],
                "api_calls": len(all_pairs),
                "total_attempts": agg_tel["total_attempts"],
                "failed_attempts": agg_tel["failed_attempts"],
                "timeout_count": agg_tel["timeout_count"],
                "drop_retries": agg_tel["drop_retries"],
                "wall_total_s": round(tp_end - tp0, 4),
                "t1_wall_s": t1_wall_s,
                "t_rel_start_s": t_rel_start,
                "t_rel_end_s": round(tp_end - t_start, 4),
                "prm_http_s": round(tier_prm_http, 4),
                "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in all_scores.values()), 2),
                "slot_wait_sum_s": round(sum(waits), 4),
                "slot_svc_sum_s": round(sum(svcs), 4),
                **_provider_stats_from_pairs(all_pairs),
            }

        tp_end = time.perf_counter()
        final_tok = sum(int(tr.get("total_tokens", 0)) for _, tr in all_pairs)
        with dump_lock:
            for coh, tr in all_pairs:
                tr_copy = dict(tr)
                tr_copy["cohort"] = coh
                tr_copy["arm"] = arm
                tr_copy["block_idx"] = block_idx
                sk = f"{coh}|{prob.problem_id}|{int(tr['sample_idx'])}"
                tr_copy["ep1_prob"] = float(all_scores.get(sk, {}).get("ep1_prob", 0.0))
                tr_copy["skip_prm"] = bool(all_scores.get(sk, {}).get("skipped", False))
                traces_dump.append(tr_copy)

        return {
            "block_idx": block_idx,
            "concurrency": concurrency,
            "arm": arm,
            "problem_id": prob.problem_id,
            "question_group_id": prob.question_group_id,
            "source": prob.source,
            "tau": tau,
            "shrink_m": shrink_m,
            "exit_reason": exit_reason,
            "k_used": k_used,
            "accepted": accepted,
            "correct": correct,
            "raw_correct": correct,
            "final_answer": final_answer,
            "conf": round(float(final_conf), 6),
            "total_tokens": final_tok,
            "retry_waste_tokens": agg_tel["retry_waste_tokens"],
            "billed_total_tokens": final_tok + agg_tel["retry_waste_tokens"],
            "api_calls": len(all_pairs),
            "total_attempts": agg_tel["total_attempts"],
            "failed_attempts": agg_tel["failed_attempts"],
            "timeout_count": agg_tel["timeout_count"],
            "drop_retries": agg_tel["drop_retries"],
            "wall_total_s": round(tp_end - tp0, 4),
            "t1_wall_s": t1_wall_s,
            "t_rel_start_s": t_rel_start,
            "t_rel_end_s": round(tp_end - t_start, 4),
            "prm_http_s": round(tier_prm_http, 4),
            "prm_gpu_ms_sum": round(sum(float(v.get("latency_ms") or 0.0) for v in all_scores.values()), 2),
            "slot_wait_sum_s": round(sum(waits), 4),
            "slot_svc_sum_s": round(sum(svcs), 4),
            **_provider_stats_from_pairs(all_pairs),
        }

    with ThreadPoolExecutor(max_workers=problem_workers) as ex:
        futs = [ex.submit(_one_prob, p) for p in probs]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"  [B3v3-Mod b={block_idx} C={concurrency} {arm} {len(rows)}/{len(probs)}] {row['problem_id']} "
                f"{row['exit_reason']} k={row['k_used']} tok={row['billed_total_tokens']} wall={row['wall_total_s']:.1f}s "
                f"fail={row['failed_attempts']} timeout={row['timeout_count']}",
                flush=True,
            )

    makespan_s = round(time.perf_counter() - t_start, 4)
    assert slots.max_in_flight <= concurrency, f"Slot leak: {slots.max_in_flight} > {concurrency}"
    pid_order = {p.problem_id: i for i, p in enumerate(probs)}
    rows.sort(key=lambda r: pid_order[r["problem_id"]])
    return {
        "block_idx": block_idx,
        "concurrency": concurrency,
        "problem_workers": problem_workers,
        "arm": arm,
        "rows": rows,
        "traces": traces_dump,
        "makespan_s": makespan_s,
        "max_in_flight_observed": slots.max_in_flight,
        "total_api_calls": slots.total_acquires,
        "slot_utilization": round(slots.total_service_s / max(1e-6, concurrency * makespan_s), 4),
    }


def summarize_5arm_report(
    out_dir: Path,
    *,
    blocks: list[dict[str, Any]],
    tau: float,
    shrink_m: float,
    health: dict[str, Any],
) -> dict[str, Any]:
    """Assemble all 5 live B3 v3 arms (exact_stop, full_pact, reasc_ltt, dualthr_ltt, fixed_k8) into unified report."""
    all_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    all_metas: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_conc_rows: dict[int, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_conc_metas: dict[int, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))

    for blk in blocks:
        b_idx = int(blk["block_idx"])
        conc = int(blk["concurrency"])
        for arm in ALL_FIVE_ARMS:
            r_path = out_dir / f"block_{b_idx}_c{conc}_{arm}_runs.jsonl"
            m_path = out_dir / f"block_{b_idx}_c{conc}_{arm}_meta.json"
            if not (r_path.is_file() and m_path.is_file()):
                continue
            rows = _load_jsonl(r_path)
            meta = json.loads(m_path.read_text(encoding="utf-8"))
            all_rows[arm].extend(rows)
            all_metas[arm].append(meta)
            by_conc_rows[conc][arm].extend(rows)
            by_conc_metas[conc][arm].append(meta)

    def _with_acc_fields(stats: dict[str, Any], arm_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not stats:
            return stats
        st = dict(stats)
        st["accepted_acc_pct"] = None if st["emp_risk_pct"] is None else round(100.0 - float(st["emp_risk_pct"]), 2)
        st["raw_majority_acc_pct"] = round(
            100.0 * sum(1 for r in arm_rows if r.get("raw_correct")) / max(1, len(arm_rows)), 2
        )
        return st

    overall = {
        arm: _with_acc_fields(_aggregate_arm_rows(arm, all_rows[arm], all_metas[arm]), all_rows[arm])
        for arm in ALL_FIVE_ARMS
        if all_rows[arm]
    }
    by_conc = {
        str(c): {
            arm: _with_acc_fields(_aggregate_arm_rows(arm, by_conc_rows[c][arm], by_conc_metas[c][arm]), by_conc_rows[c][arm])
            for arm in ALL_FIVE_ARMS
            if by_conc_rows[c][arm]
        }
        for c in sorted(by_conc_rows)
    }

    fk8 = overall.get("fixed_k8", {})
    if fk8:
        base_mean_tok = max(1.0, float(fk8["mean_billed_tokens"]))
        base_mean_k = max(1e-6, float(fk8["avg_k"]))
        base_tp = max(1e-6, float(fk8["throughput_prob_per_h"]))
        for stats in overall.values():
            stats["billed_token_saving_vs_k8_pct"] = round(100.0 * (1.0 - float(stats["mean_billed_tokens"]) / base_mean_tok), 2)
            stats["api_call_saving_vs_k8_pct"] = round(100.0 * (1.0 - float(stats["avg_k"]) / base_mean_k), 2)
            stats["throughput_gain_vs_k8_pct"] = round(100.0 * (float(stats["throughput_prob_per_h"]) / base_tp - 1.0), 2)

    lock_sha = hashlib.sha256(WP16_LOCK_PATH.read_bytes()).hexdigest()[:12] if WP16_LOCK_PATH.is_file() else "none"
    report = {
        "experiment": "PACT_B3_v3_5Arm_Live_Concurrency",
        "wp16_lock_sha256_prefix": lock_sha,
        "tau": tau,
        "shrink_m": shrink_m,
        "prm_health": health,
        "overall_arms": overall,
        "by_concurrency": by_conc,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pact_b3_v3_5arm_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    labels = {
        "full_pact": "**`Full-PACT (2→4→8)`**",
        "exact_stop": "**`Exact-Stop (2→4→6→8)`**",
        "reasc_ltt": "**`ReASC_LTT (2→4→8)`**",
        "dualthr_ltt": "**`DualThr_LTT (2→4→8)`**",
        "fixed_k8": "**`Fixed-K8 (Selective)`**",
    }
    md = [
        "# PACT B3 v3 五臂全随机实时在线并发基准总报告",
        "",
        f"- **预锁定参数**：`wp16_lock={lock_sha}`, `tau={tau}`, `shrink_m={shrink_m}`, 数据集=`B1_New140` 独立抽样（与 B3 v2 零重叠）",
        f"- **远程 PRM 服务**：`{health.get('gpu', 'unknown')}` (`lora_sha256={str(health.get('lora_sha256', ''))[:12]}...`)",
        "",
        "## 1. 五臂全随机并发综合对照（含重试废料计费与真实端到端吞吐）",
        "",
        "| 策略臂 | 题数 | `Makespan` ↓ | 吞吐 (题/h) ↑ | 槽利用 | 成功请求 (`Avg K`) | 计费总 Token (`均/题`) ↓ | 净省 vs `K8` | `P50 / P95` | 覆盖 / 已答正确率 / 风险 / C100 | 失败 / 超时 / PRM GPU |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_key in ("full_pact", "exact_stop", "reasc_ltt", "dualthr_ltt", "fixed_k8"):
        st = overall.get(arm_key)
        if not st:
            continue
        acc_str = "NA" if st["accepted_acc_pct"] is None else f"{st['accepted_acc_pct']:.2f}%"
        rk = "NA" if st["emp_risk_pct"] is None else f"{st['emp_risk_pct']:.2f}%"
        sv = f"{st.get('billed_token_saving_vs_k8_pct', 0.0):+.2f}%"
        md.append(
            f"| {labels[arm_key]} | {st['n_problems']} | {st['makespan_sum_s']:.1f}s | {st['throughput_prob_per_h']:.2f} | {st['slot_utilization']*100:.1f}% "
            f"| {st['api_calls']} (`{st['avg_k']:.2f}`) | {st['billed_total_tokens']:,} (`{st['mean_billed_tokens']:,.0f}`) | **{sv}** "
            f"| {st['prob_wall_p50_s']:.1f}s / {st['prob_wall_p95_s']:.1f}s "
            f"| {st['emp_coverage_pct']:.1f}% / {acc_str} / {rk} / {st['correct_per_100']:.2f} "
            f"| {st['failed_attempts']} / {st['timeout_count']} / {st['prm_gpu_sum_s']:.2f}s |"
        )
    if fk8:
        fk8_acc = "NA" if fk8["accepted_acc_pct"] is None else f"{fk8['accepted_acc_pct']:.2f}%"
        md.extend(["", f"- **`Fixed-K8` 无选择门原始全答正确率（Raw Majority Acc）**：`{fk8['raw_majority_acc_pct']:.2f}%`（vs 选择门过滤后已答正确率 `{fk8_acc}` / `C100={fk8['correct_per_100']:.2f}%`）。"])

    md.extend(["", "## 2. 分并发槽位（`C=4` vs `C=8`）表现", "", "| 并发 `C` | 策略臂 | 题数 | Makespan ↓ | 吞吐 ↑ | 计费 Token (`Avg K`) | P50 / P95 | 覆盖 / 已答正确率 / 风险 / C100 |", "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for c_str, arms_blk in by_conc.items():
        for arm_key in ("full_pact", "exact_stop", "reasc_ltt", "dualthr_ltt", "fixed_k8"):
            st = arms_blk.get(arm_key)
            if not st:
                continue
            acc_str = "NA" if st["accepted_acc_pct"] is None else f"{st['accepted_acc_pct']:.2f}%"
            rk = "NA" if st["emp_risk_pct"] is None else f"{st['emp_risk_pct']:.2f}%"
            md.append(
                f"| `{c_str}` | `{arm_key}` | {st['n_problems']} | {st['makespan_sum_s']:.1f}s | {st['throughput_prob_per_h']:.2f} "
                f"| {st['billed_total_tokens']:,} (`{st['avg_k']:.2f}`) | {st['prob_wall_p50_s']:.1f}s / {st['prob_wall_p95_s']:.1f}s "
                f"| {st['emp_coverage_pct']:.1f}% / {acc_str} / {rk} / {st['correct_per_100']:.2f} |"
            )

    md.extend(["", "## 3. 退出分布与提供商分账", ""])
    for arm_key in ("full_pact", "exact_stop", "reasc_ltt", "dualthr_ltt", "fixed_k8"):
        st = overall.get(arm_key)
        if not st:
            continue
        md.append(
            f"- **`{arm_key}`**：退出=`{st['exit_reasons']}`；"
            f"DeepSeek `{st['deepseek_calls']}` 次 (`{st['deepseek_tokens']:,}` tok)，Qwen3.8 `{st['qwen38_calls']}` 次 (`{st['qwen38_tokens']:,}` tok)；"
            f"`waste_tok={st['retry_waste_tokens']:,}`, `drop_retries={st['drop_retries']}`, `task_errors={st['task_error_count']}`"
        )
    (out_dir / "PACT_B3_V3_5ARM_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def _run_dry_run_mock(tmp_dir: Path | None = None) -> dict[str, Any]:
    """Verify live online ReASC_LTT & DualThr_LTT parity against offline eval_modern_baselines_paths."""
    from scripts.colab_l4_prm_service import _make_handler, _ThreadingHTTPServer

    probs = _load_b3v3_problems(n_problems=12, block_size=6, seed=42)
    prob_map = {p.problem_id: p for p in probs}
    blocks = [
        {"block_idx": 0, "concurrency": 2, "problem_workers": 4, "problem_ids": [p.problem_id for p in probs[:6]], "arm_order": ["reasc_ltt", "dualthr_ltt"]},
        {"block_idx": 1, "concurrency": 4, "problem_workers": 8, "problem_ids": [p.problem_id for p in probs[6:12]], "arm_order": ["dualthr_ltt", "reasc_ltt"]},
    ]

    class _MockClient:
        def __init__(self, cohort: str) -> None:
            self.cohort = cohort

        def complete_messages(self, messages: list[dict[str, str]], *, role: str, **kwargs: Any) -> tuple[str, str, CallRecord]:
            time.sleep(0.01)
            txt_p = messages[0]["content"]
            pid_idx = next(i for i, pr in enumerate(probs) if pr.problem in txt_p)
            ref = probs[pid_idx].reference_answer
            s_idx = int(role.split("_s")[-1])
            case = pid_idx % 4
            if case == 0:
                ans, tag = ref, "HIGH"
            elif case == 1:
                ans, tag = f"wrong_{self.cohort}_{s_idx}", "LOW"
            elif case == 2:
                ans, tag = ref, ("HIGH" if s_idx == 0 else "MED")
            else:
                ans, tag = ref, "MID"
            return f"[{tag}] Reasoning.\n\n\\boxed{{{ans}}}", "r", CallRecord(
                role=role, model=COHORT_TO_MODEL[self.cohort], key_env="MOCK", ok=True,
                prompt_tokens=100, output_tokens=300, reasoning_tokens=150, total_tokens=400, finish_reason="stop", latency_s=0.01,
            )

    def _mock_score(problem: str, steps: list[str], trace_key: str, skip_prm: bool) -> dict[str, Any]:
        joined = "\n".join(steps)
        p = 0.96 if "[HIGH]" in joined else (0.76 if "[MED]" in joined else (0.52 if "[MID]" in joined else 0.12))
        return {"trace_key": trace_key, "ep1_prob": p, "ep1_margin": 2.0, "prm_last": p, "n_steps": len(steps), "n_tokens": 100, "skipped": False, "latency_ms": 0.5}

    handler = _make_handler(health_fn=lambda: {"ok": True, "gpu": "MOCK_L4"}, score_fn=_mock_score, auth_token="mocktok")
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    ctx_dir = tempfile.TemporaryDirectory() if tmp_dir is None else None
    run_out = tmp_dir if tmp_dir is not None else Path(ctx_dir.name)  # type: ignore[union-attr]
    try:
        prm_client = _SafeHttpPrmClient(f"http://127.0.0.1:{port}", auth_token="mocktok")
        clients = {"deepseek": _MockClient("deepseek"), "qwen3_8": _MockClient("qwen3_8")}
        for blk in blocks:
            b_idx, conc = int(blk["block_idx"]), int(blk["concurrency"])
            b_probs = [prob_map[pid] for pid in blk["problem_ids"]]
            for arm in blk["arm_order"]:
                res = _run_modern_arm_on_block(
                    arm, b_probs, clients, prm_client,
                    block_idx=b_idx, tau=0.6368, shrink_m=1.0, concurrency=conc, problem_workers=int(blk["problem_workers"]),
                )
                assert res["max_in_flight_observed"] <= conc
                (run_out / f"block_{b_idx}_c{conc}_{arm}_runs.jsonl").write_text("\n".join(json.dumps(r) for r in res["rows"]) + "\n", encoding="utf-8")
                (run_out / f"block_{b_idx}_c{conc}_{arm}_meta.json").write_text(json.dumps({"concurrency": conc, "makespan_s": res["makespan_s"], "max_in_flight_observed": res["max_in_flight_observed"]}), encoding="utf-8")

        # Synthesize full 8-trace deterministic paths & assert 100% parity with offline eval_modern_baselines_paths
        full_paths: list[list[dict[str, Any]]] = []
        wmap: dict[str, float] = {}
        for pr in probs:
            path8: list[dict[str, Any]] = []
            for s_idx in range(4):
                for coh in ("deepseek", "qwen3_8"):
                    txt, _, rec = clients[coh].complete_messages([{"role": "user", "content": pr.problem}], role=f"b3v3_s{s_idx}")
                    tk = f"{coh}|{pr.problem_id}|{s_idx}"
                    ans = pr.reference_answer if pr in probs and (probs.index(pr) % 4 != 1) else f"wrong_{coh}_{s_idx}"
                    sc = _mock_score(pr.problem, [txt], tk, False)["ep1_prob"]
                    wmap[tk] = sc
                    path8.append({
                        "problem_id": pr.problem_id, "question_group_id": pr.question_group_id, "trace_key": tk,
                        "extracted_answer": ans, "correct": ans == pr.reference_answer, "total_tokens": int(rec.total_tokens),
                        "is_length_truncated": False, "skip_prm": False,
                    })
            full_paths.append(path8)

        mod = eval_modern_baselines_paths(full_paths, lambda t: wmap[t["trace_key"]], (2, 4, 8), m=1.0, reas_thresh=0.72)
        re_rows = {r["problem_id"]: r for b in range(2) for r in _load_jsonl(run_out / f"block_{b}_c{2 if b==0 else 4}_reasc_ltt_runs.jsonl")}
        du_rows = {r["problem_id"]: r for b in range(2) for r in _load_jsonl(run_out / f"block_{b}_c{2 if b==0 else 4}_dualthr_ltt_runs.jsonl")}
        for i, pr in enumerate(probs):
            re_r = re_rows[pr.problem_id]
            assert int(re_r["k_used"]) == int(mod["reas"]["k_end"][i])
            assert bool(re_r["accepted"]) == bool(mod["reas"]["has"][i] and float(mod["reas"]["conf"][i]) >= 0.6368)
            assert bool(re_r["correct"]) == bool(re_r["accepted"] and mod["reas"]["corr"][i])

            # DualThr manual parity against tau_hi=0.6368, tau_lo=0.30
            du_r = du_rows[pr.problem_id]
            k_exp, acc_exp = 8, False
            for k_cp in (2, 4, 8):
                sub = full_paths[i][:k_cp]
                ws = [wmap[t["trace_key"]] for t in sub]
                rr, _ = compute_tpcs_support(sub, ws, variant="full_tpcs")
                sk = float(rr["winner_weight_sum"]) / (float(k_cp) + 1.0)
                if rr["majority_answer"] is not None and sk >= 0.6368:
                    k_exp, acc_exp = k_cp, True
                    break
                if k_cp < 8 and sk < 0.30:
                    k_exp, acc_exp = k_cp, False
                    break
            assert int(du_r["k_used"]) == k_exp
            assert bool(du_r["accepted"]) == acc_exp

        rep = summarize_5arm_report(run_out, blocks=blocks, tau=0.6368, shrink_m=1.0, health={"gpu": "MOCK_L4", "lora_sha256": "mockdeadbeef"})
        print(f"[B3v3-Mod] --dry-run-mock PASSED (12 problems, 0 parity mismatches, arms={list(rep['overall_arms'].keys())})", flush=True)
        return rep
    finally:
        srv.shutdown()
        srv.server_close()
        if ctx_dir is not None:
            ctx_dir.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Modern Adaptive Stopping Runner (ReASC_LTT + DualThr_LTT) for B3 v3.")
    parser.add_argument("--problems", type=Path, default=DEFAULT_NEW140_PROBLEMS)
    parser.add_argument("--answer-key", type=Path, default=DEFAULT_NEW140_KEY)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-problems", type=int, default=36)
    parser.add_argument("--block-size", type=int, default=6)
    parser.add_argument("--tau", type=float, default=0.6368)
    parser.add_argument("--shrink-m", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prm-url", default="")
    parser.add_argument("--auth-token", default=os.environ.get("PRM_AUTH_TOKEN", ""))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run-mock", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    if args.dry_run_mock:
        _run_dry_run_mock()
        return

    sched_path = args.out_dir / "b3v3_schedule.json"
    if not sched_path.is_file():
        raise FileNotFoundError(f"Missing persisted schedule: {sched_path}")
    mod_blocks = _build_modern_block_schedule(sched_path)

    if args.summarize_only:
        base_rep = json.loads((args.out_dir / "pact_b3_v3_report.json").read_text(encoding="utf-8")) if (args.out_dir / "pact_b3_v3_report.json").is_file() else {}
        rep = summarize_5arm_report(args.out_dir, blocks=mod_blocks, tau=args.tau, shrink_m=args.shrink_m, health=base_rep.get("prm_health", {}))
        print(f"[B3v3-Mod] 5-arm report refreshed -> {args.out_dir / 'PACT_B3_V3_5ARM_REPORT.md'} ({list(rep['overall_arms'].keys())})", flush=True)
        return

    if not args.prm_url:
        raise ValueError("Live execution requires --prm-url pointing to the active Colab L4 /score server.")

    refreshed = _configure_live_providers()
    print(f"[B3v3-Mod] Configured live clients; refreshed HKCU keys={refreshed}", flush=True)
    prm_client = _SafeHttpPrmClient(args.prm_url, auth_token=args.auth_token)
    health = prm_client.check_health()
    print(f"[B3v3-Mod] Remote PRM health OK: {json.dumps(health)}", flush=True)
    clients = {"deepseek": _TelemetrySSEClient(model=MODEL_DS), "qwen3_8": _TelemetrySSEClient(model=MODEL_Q38)}

    probs = _load_b3v3_problems(args.problems, args.answer_key, n_problems=args.n_problems, block_size=args.block_size, seed=args.seed)
    prob_map = {p.problem_id: p for p in probs}

    for blk in mod_blocks:
        b_idx = int(blk["block_idx"])
        conc = int(blk["concurrency"])
        pw = int(blk["problem_workers"])
        b_probs = [prob_map[pid] for pid in blk["problem_ids"]]
        for arm in blk["arm_order"]:
            r_path = args.out_dir / f"block_{b_idx}_c{conc}_{arm}_runs.jsonl"
            t_path = args.out_dir / f"block_{b_idx}_c{conc}_{arm}_traces.jsonl"
            m_path = args.out_dir / f"block_{b_idx}_c{conc}_{arm}_meta.json"
            if args.resume and r_path.is_file() and m_path.is_file():
                print(f"[B3v3-Mod] Resume skip block={b_idx} C={conc} arm={arm} (already persisted).", flush=True)
                continue
            print(f"[B3v3-Mod] Starting block={b_idx} C={conc} pw={pw} arm={arm} (n={len(b_probs)})...", flush=True)
            res = _run_modern_arm_on_block(
                arm, b_probs, clients, prm_client,
                block_idx=b_idx, tau=args.tau, shrink_m=args.shrink_m, concurrency=conc, problem_workers=pw,
            )
            r_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res["rows"]) + "\n", encoding="utf-8")
            t_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in res["traces"]) + "\n", encoding="utf-8")
            m_path.write_text(
                json.dumps(
                    {
                        "block_idx": b_idx,
                        "concurrency": conc,
                        "problem_workers": pw,
                        "arm": arm,
                        "makespan_s": res["makespan_s"],
                        "max_in_flight_observed": res["max_in_flight_observed"],
                        "total_api_calls": res["total_api_calls"],
                        "slot_utilization": res["slot_utilization"],
                        "prm_health": health,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            summarize_5arm_report(args.out_dir, blocks=mod_blocks, tau=args.tau, shrink_m=args.shrink_m, health=health)

    rep = summarize_5arm_report(args.out_dir, blocks=mod_blocks, tau=args.tau, shrink_m=args.shrink_m, health=health)
    print(f"[B3v3-Mod] COMPLETE -> {args.out_dir / 'PACT_B3_V3_5ARM_REPORT.md'} ({list(rep['overall_arms'].keys())})", flush=True)


if __name__ == "__main__":
    main()
