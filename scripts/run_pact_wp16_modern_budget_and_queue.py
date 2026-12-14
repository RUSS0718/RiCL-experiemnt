"""WP-16 Modern Baselines Under Unified Budget Constraints (Part A) & Live Synchronization-Barrier Queue Replay (Part B)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import heapq
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from scripts.run_pact_p0_frontier import LTT_DELTA, MAX_GRID_POINTS, _data_independent_fixed_grid
from scripts.run_pact_stage0_redteam import _split_group_ids_50_50
from scripts.run_pact_upgrade_suite import _load_jsonl
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _load_wp16_cohorts
from scripts.wp16_evaluators import (
    calibrate_and_eval_arm,
    eval_modern_baselines_paths,
    evaluate_5arm_paths,
    make_static_ltt_tensors,
    prefix_decisions_safe,
)
from scripts.wp16_experiments import _build_pooled_math, _clipped_sfn, _extract_paths_and_gids

OUT_DIR = REPO_ROOT / "results" / "pact_wp16"
LIVE_B3V3_DIR = REPO_ROOT / "results" / "pact_b3_v3_randomized_live"
BUDGET_FRACS: tuple[float, ...] = (0.55, 0.65, 0.75, 0.85)
PRUNE_EPS = 1e-11


def run_part_a_modern_budget_table() -> dict[str, Any]:
    """Evaluate all 6 unified-LTT (M=40) modern methods under explicit token budget caps (0.55x..0.85x Full)."""
    cohorts = _load_wp16_cohorts()
    pooled_math = _build_pooled_math(cohorts, MATH_SOURCE_COHORTS)

    specs: list[tuple[str, dict[str, Any], str, str, str, tuple[int, ...], bool]] = [
        ("Pooled-Math-911 (Het 2->4->8)", pooled_math, "het", "", "p_adapt", (2, 4, 8), True),
        ("GPQA-Diamond Science (Het 2->4->8)", cohorts["GPQA-Diamond"], "het", "", "p_adapt", (2, 4, 8), True),
        ("frozen200 (RF_7B 2->4->8)", cohorts["frozen200"], "het", "", "RF_7B_last", (2, 4, 8), True),
        ("frozen200 (RF_1.5B 2->4->8)", cohorts["frozen200"], "het", "", "RF_1.5B_last", (2, 4, 8), True),
        ("Pooled-Math-911 (Homo DS 1->2->4)", pooled_math, "homo", "A", "p_adapt", (1, 2, 4), False),
        ("Pooled-Math-911 (Homo Q38 1->2->4)", pooled_math, "homo", "B", "p_adapt", (1, 2, 4), False),
    ]

    results: dict[str, Any] = {}
    for label, ds, mode, fam, skey, ck, h_ag in specs:
        paths, gids, _ = _extract_paths_and_gids(ds, mode=mode, family=fam or "A", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"][skey])
        horizon = ck[-1]
        grid = _data_independent_fixed_grid(float(horizon) / (float(horizon) + 1.0), MAX_GRID_POINTS)
        res5 = evaluate_5arm_paths(paths, sfn, ck, grid, m=1.0, het_tier1_agree=h_ag, assert_exact=True)
        mod = eval_modern_baselines_paths(paths, sfn, ck, m=1.0)

        cal_gids, _ = _split_group_ids_50_50(gids)
        cal_set = set(cal_gids)
        cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
        eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)
        cal_full_tok = float(np.mean(res5["full_tok"][0, cal_pos]))
        eval_full_tok = float(np.mean(res5["full_tok"][0, eval_pos]))

        tensors: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {
            "Full_PACT": (res5["pact_acc"], res5["pact_corr"], res5["pact_tok"], 40),
            "Exact_Stop": (res5["exact_acc"], res5["exact_corr"], res5["exact_tok"], 40),
        }
        for nm, disp in (("reas", "ReASC_LTT"), ("asc", "ASC_LTT"), ("esc", "ESC_LTT")):
            d = mod[nm]
            a_m, c_m, t_m = make_static_ltt_tensors(d["has"], d["corr"], d["conf"], d["tok"], grid)
            tensors[disp] = (a_m, c_m, t_m, 40)
        dt = mod["dual_thr"]
        tensors["DualThr_LTT"] = (dt["acc"], dt["corr"], dt["tok"], len(dt["pairs"]))

        by_cap: dict[str, Any] = {}
        for frac in BUDGET_FRACS:
            b_cal = float(frac) * cal_full_tok
            b_eval = float(frac) * eval_full_tok
            cap_key = f"{frac:.2f}x"
            by_cap[cap_key] = {}
            for a in (0.10, 0.15):
                ak = f"{a:.2f}"
                row_a: dict[str, Any] = {}
                for nm, (am, cm, tm, nh) in tensors.items():
                    ev = calibrate_and_eval_arm(
                        am[:, cal_pos], cm[:, cal_pos], tm[:, cal_pos],
                        am[:, eval_pos], cm[:, eval_pos], tm[:, eval_pos],
                        (a,), n_hypotheses=nh, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True,
                    )[a]
                    within = bool(ev["mean_tok"] <= b_eval + 1e-6)
                    row_a[nm] = {
                        "certified": ev["certified"],
                        "within_eval_budget": within,
                        "c100": round(ev["correct_per_100"], 2),
                        "feasible_c100": round(ev["correct_per_100"], 2) if (ev["certified"] and within) else 0.0,
                        "coverage_pct": round(ev["coverage"] * 100.0, 2),
                        "risk_pct": round(ev["conditional_risk"] * 100.0, 2) if ev["conditional_risk"] is not None else None,
                        "mean_tok": round(ev["mean_tok"], 1),
                    }
                by_cap[cap_key][ak] = row_a
        results[label] = {"cal_full_tok": round(cal_full_tok, 1), "eval_full_tok": round(eval_full_tok, 1), "by_cap": by_cap}
    return results


def _load_live_k8_paths(live_dir: Path) -> tuple[list[list[dict[str, Any]]], list[str]]:
    """Reassemble canonical [DS0, Q0, ..., DS3, Q3] paths from persisted B3 v3 Fixed-K8 live traces."""
    sched_path = live_dir / "b3v3_schedule.json"
    if not sched_path.is_file():
        return [], []
    blocks = json.loads(sched_path.read_text(encoding="utf-8"))
    ordered_pids: list[str] = [pid for blk in blocks for pid in blk["problem_ids"]]
    traces_by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for blk in blocks:
        b_idx, conc = int(blk["block_idx"]), int(blk["concurrency"])
        tp = live_dir / f"block_{b_idx}_c{conc}_fixed_k8_traces.jsonl"
        if not tp.is_file():
            return [], []
        for tr in _load_jsonl(tp):
            traces_by_pid[str(tr["problem_id"])].append(tr)

    paths: list[list[dict[str, Any]]] = []
    out_pids: list[str] = []
    for pid in ordered_pids:
        items = traces_by_pid.get(pid, [])
        ds = sorted([x for x in items if x.get("cohort") == "deepseek"], key=lambda x: int(x["sample_idx"]))[:4]
        qw = sorted([x for x in items if x.get("cohort") != "deepseek"], key=lambda x: int(x["sample_idx"]))[:4]
        if len(ds) < 4 or len(qw) < 4:
            return [], []
        paths.append([x for pair in zip(ds, qw, strict=True) for x in pair])
        out_pids.append(pid)
    return paths, out_pids


def simulate_queue_barrier_ablation(
    paths: list[list[dict[str, Any]]],
    *,
    concurrencies: tuple[int, ...] = (2, 4, 8, 16),
    tau: float = 0.6368,
    shrink_m: float = 1.0,
    prm_step_s: float = 0.25,
) -> list[dict[str, Any]]:
    """Deterministic discrete-event concurrency simulation across synchronization-barrier schedules."""
    policies: list[tuple[str, tuple[int, ...]]] = [
        ("Fixed_K8_1Barrier", (8,)),
        ("Exact_Stop_248_3Barriers", (2, 4, 8)),
        ("Exact_Stop_2468_4Barriers", (2, 4, 6, 8)),
        ("Full_PACT_248", (2, 4, 8)),
        ("ReASC_LTT_248", (2, 4, 8)),
        ("DualThr_LTT_248", (2, 4, 8)),
    ]
    rows_out: list[dict[str, Any]] = []
    horizon = 8
    cutoff = (float(horizon) + float(shrink_m)) * float(tau)

    for conc in concurrencies:
        p_workers = max(conc, 2 * conc)
        for pname, ck in policies:
            tiers_split: list[tuple[int, int]] = []
            prev_k = 0
            for k in ck:
                tiers_split.append((prev_k, k))
                prev_k = k

            waiting = collections.deque(
                [
                    {
                        "p_idx": i,
                        "path": p,
                        "tier_idx": 0,
                        "active": [],
                        "pending": 0,
                        "t_start": None,
                        "t_end": 0.0,
                        "acc": False,
                        "corr": False,
                        "k_used": 8,
                    }
                    for i, p in enumerate(paths)
                ]
            )
            free_slots = conc
            ready: collections.deque[tuple[dict[str, Any], dict[str, Any]]] = collections.deque()
            heap: list[tuple[float, int, str, Any]] = []
            seq = 0
            now = 0.0
            done: list[dict[str, Any]] = []
            active_probs = 0
            tot_calls = 0
            tot_svc = 0.0

            def _enq(
                st: dict[str, Any],
                cur_t: float,
                _ts: list[tuple[int, int]] = tiers_split,
                _rd: collections.deque[tuple[dict[str, Any], dict[str, Any]]] = ready,
            ) -> None:
                if st["t_start"] is None:
                    st["t_start"] = cur_t
                lo, hi = _ts[st["tier_idx"]]
                chunk = st["path"][lo:hi]
                st["pending"] = len(chunk)
                for tr in chunk:
                    _rd.append((st, tr))

            while len(done) < len(paths):
                while waiting and active_probs < p_workers:
                    st = waiting.popleft()
                    active_probs += 1
                    _enq(st, now)
                while free_slots > 0 and ready:
                    st, tr = ready.popleft()
                    free_slots -= 1
                    lat = max(0.05, float(tr.get("latency_s") or 1.0))
                    tot_calls += 1
                    tot_svc += lat
                    seq += 1
                    heapq.heappush(heap, (now + lat, seq, "JOB_DONE", (st, tr)))
                if not heap:
                    break
                ev_t, _, ev_type, payload = heapq.heappop(heap)
                now = ev_t
                if ev_type == "JOB_DONE":
                    st, tr = payload
                    free_slots += 1
                    st["active"].append(tr)
                    st["pending"] -= 1
                    if st["pending"] == 0:
                        seq += 1
                        heapq.heappush(heap, (now + prm_step_s, seq, "PRM_DONE", st))
                else:
                    st = payload
                    trs = st["active"]
                    k_sz = len(trs)
                    ws = [0.0 if t.get("skip_prm") else float(t.get("ep1_prob", 0.0)) for t in trs]
                    res, _ = compute_tpcs_support(trs, ws, variant="full_tpcs")
                    has = res["majority_answer"] is not None
                    corr = bool(has and res["majority_correct"])
                    s_shr = float(res["winner_weight_sum"]) / (float(k_sz) + float(shrink_m))
                    is_last = st["tier_idx"] == len(tiers_split) - 1
                    stop_now = is_last

                    if pname == "Fixed_K8_1Barrier":
                        st["acc"] = bool(has and s_shr >= tau)
                        st["corr"] = bool(st["acc"] and corr)
                        stop_now = True
                    elif pname.startswith("Exact_Stop"):
                        if not is_last:
                            cans = ensure_canonical_answers(trs)
                            masses: dict[str, float] = {}
                            for tr_i, c_i, w_i in zip(trs, cans, ws, strict=True):
                                if (not tr_i.get("is_length_truncated")) and (c_i is not None) and (not tr_i.get("skip_prm")):
                                    masses[c_i] = masses.get(c_i, 0.0) + w_i
                            _, act = prefix_decisions_safe(masses, horizon - k_sz, cutoff)
                            if act == "reject":
                                st["acc"], st["corr"], stop_now = False, False, True
                            elif act == "answer":
                                st["acc"], st["corr"], stop_now = True, corr, True
                        else:
                            st["acc"] = bool(has and s_shr >= tau)
                            st["corr"] = bool(st["acc"] and corr)
                            stop_now = True
                    elif pname == "Full_PACT_248":
                        cans = ensure_canonical_answers(trs)
                        can_acc = has
                        if k_sz == 2:
                            ok0 = (not trs[0].get("is_length_truncated")) and (cans[0] is not None) and (not trs[0].get("skip_prm"))
                            ok1 = (not trs[1].get("is_length_truncated")) and (cans[1] is not None) and (not trs[1].get("skip_prm"))
                            can_acc = bool(can_acc and ok0 and ok1 and cans[0] == cans[1])
                        ub = (float(res["winner_weight_sum"]) + float(horizon - k_sz)) / (float(horizon) + float(shrink_m))
                        if can_acc and s_shr >= tau:
                            st["acc"], st["corr"], stop_now = True, corr, True
                        elif (not is_last) and ub < tau - PRUNE_EPS or is_last:
                            st["acc"], st["corr"], stop_now = False, False, True
                    elif pname == "ReASC_LTT_248":
                        cans = ensure_canonical_answers(trs)
                        w_by_c: dict[str, float] = {}
                        w_tot = 0.0
                        for tr_i, c_i, w_i in zip(trs, cans, ws, strict=True):
                            if (not tr_i.get("is_length_truncated")) and (c_i is not None) and (not tr_i.get("skip_prm")):
                                w_by_c[c_i] = w_by_c.get(c_i, 0.0) + w_i
                                w_tot += w_i
                        lead_w = max(w_by_c.values(), default=0.0)
                        conc_v = lead_w / max(1.0, w_tot + 0.5)
                        mean_v = lead_w / max(1, sum(1 for c_i in cans if c_i is not None))
                        if is_last or (has and min(conc_v, mean_v) >= 0.72 and s_shr >= 0.40):
                            st["acc"] = bool(has and s_shr >= tau)
                            st["corr"] = bool(st["acc"] and corr)
                            stop_now = True
                    elif pname == "DualThr_LTT_248":
                        if has and s_shr >= tau:
                            st["acc"], st["corr"], stop_now = True, corr, True
                        elif (not is_last) and (s_shr < 0.30) or is_last:
                            st["acc"], st["corr"], stop_now = False, False, True

                    if stop_now:
                        st["k_used"] = k_sz
                        st["t_end"] = now
                        done.append(st)
                        active_probs -= 1
                    else:
                        st["tier_idx"] += 1
                        _enq(st, now)

            mk = max((float(s["t_end"]) for s in done), default=0.0)
            walls = np.asarray([float(s["t_end"]) - float(s["t_start"]) for s in done], dtype=np.float64)
            tok_sum = sum(sum(int(t["total_tokens"]) for t in s["active"]) for s in done)
            n_acc = sum(1 for s in done if s["acc"])
            n_corr = sum(1 for s in done if s["corr"])
            rows_out.append(
                {
                    "concurrency": conc,
                    "policy": pname,
                    "n_problems": len(done),
                    "makespan_s": round(mk, 2),
                    "throughput_prob_per_h": round(len(done) * 3600.0 / max(1e-6, mk), 2),
                    "slot_utilization_pct": round(100.0 * tot_svc / max(1e-6, conc * mk), 1),
                    "avg_k": round(tot_calls / max(1, len(done)), 3),
                    "mean_tokens": round(tok_sum / max(1, len(done)), 1),
                    "p50_wall_s": round(float(np.percentile(walls, 50)), 2),
                    "p95_wall_s": round(float(np.percentile(walls, 95)), 2),
                    "coverage_pct": round(100.0 * n_acc / max(1, len(done)), 2),
                    "c100": round(100.0 * n_corr / max(1, len(done)), 2),
                    "risk_pct": round(100.0 * (n_acc - n_corr) / n_acc, 2) if n_acc > 0 else None,
                }
            )
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-16 Modern Baselines Budget-Constrained Table & Queue Barrier Replay.")
    parser.add_argument("--skip-queue", action="store_true")
    args = parser.parse_args()

    part_a = run_part_a_modern_budget_table()
    part_b: list[dict[str, Any]] = []
    if not args.skip_queue:
        paths, pids = _load_live_k8_paths(LIVE_B3V3_DIR)
        if paths:
            part_b = simulate_queue_barrier_ablation(paths)
            print(f"[modern-budget-queue] Queue replay ran on {len(pids)} live K=8 trace paths -> {len(part_b)} policy rows.", flush=True)
        else:
            print("[modern-budget-queue] Full 36 live Fixed-K8 traces not complete yet; skipped queue part.", flush=True)

    payload = {"part_a_modern_budget_constraints": part_a, "part_b_queue_barrier_ablation": part_b}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "modern_budget_and_queue_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# WP-16 Modern Baselines Budget-Constrained Comparison & Synchronization-Barrier Replay",
        "",
        "## Part A. Unified-LTT (`M=40`) 6-Arm Head-to-Head Under Explicit Token Budget Caps",
        "",
        "| Cohort & Budget Cap (`α`) | `Full_PACT` C100 (Feas/Tok) | `Exact_Stop` C100 (Feas/Tok) | `ReASC_LTT` C100 (Feas/Tok) | `ASC_LTT` C100 (Feas/Tok) | `ESC_LTT` C100 (Feas/Tok) | `DualThr_LTT` C100 (Feas/Tok) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, info in part_a.items():
        for frac in BUDGET_FRACS:
            ckey = f"{frac:.2f}x"
            for ak in ("0.10", "0.15"):
                row = info["by_cap"][ckey][ak]
                cells = []
                for nm in ("Full_PACT", "Exact_Stop", "ReASC_LTT", "ASC_LTT", "ESC_LTT", "DualThr_LTT"):
                    d = row[nm]
                    tag = "OK" if (d["certified"] and d["within_eval_budget"]) else ("Over" if d["certified"] else "NoCert")
                    cells.append(f"{d['c100']:.2f} ({tag}/{d['mean_tok']/1000:.1f}k)")
                md.append(f"| `{label}` @ {ckey} (`α={ak}`) | " + " | ".join(cells) + " |")

    if part_b:
        md.extend(
            [
                "",
                "## Part B. Synchronization-Barrier Queue Ablation Over Recorded Live B3 v3 `K=8` Latencies",
                "",
                "| Concurrency `C` | Policy | Makespan ↓ | Throughput (prob/h) ↑ | Slot Util | Avg K | Mean Tokens | P50 / P95 | Cov / C100 / Risk |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in part_b:
            rk = "NA" if r["risk_pct"] is None else f"{r['risk_pct']:.2f}%"
            md.append(
                f"| `{r['concurrency']}` | `{r['policy']}` | {r['makespan_s']:.1f}s | {r['throughput_prob_per_h']:.2f} "
                f"| {r['slot_utilization_pct']:.1f}% | {r['avg_k']:.2f} | {r['mean_tokens']:,.0f} "
                f"| {r['p50_wall_s']:.1f}s / {r['p95_wall_s']:.1f}s | {r['coverage_pct']:.1f}% / {r['c100']:.2f} / {rk} |"
            )

    (OUT_DIR / "PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[modern-budget-queue] Saved -> {OUT_DIR / 'PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
