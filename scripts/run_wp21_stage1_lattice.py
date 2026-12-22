"""WP21 Stage 1: Information-Lattice Safe Parallelism & Competitive Boost Phase Map (0 API / 0 GPU).

Strictly read-only on all historical archives; never touches reserve_80 or pilot300_reserve_1996.
Writes compact structured JSON/TSV artifacts under ``results/pact_wp21/stage1_lattice/``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import csv
import datetime as dt
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.run_wp19_p1_advantage_laws import _load_all_pools
from scripts.run_wp19_p2_live_confirm import _pad_traces_for_replay, _slot_wall_latency
from scripts.run_wp20_offline_suite import (
    OUT_DIR as WP20_OUT_DIR,
)
from scripts.run_wp20_offline_suite import (
    WP19_P2_OUT_DIR,
    _load_main100_hard_data,
)
from scripts.wp17_common import load_jsonl
from sharppar.parallel import (
    DecisionConfig,
    PolicySpec,
    build_fixed40_grid,
    build_proposition1_indistinguishability_witnesses,
    compute_protocol_safe_static_schedule,
    precompute_full_depth_states,
    simulate_information_lattice_path,
    verify_information_lattice_h_le_6_oracle,
    verify_proposition2_competitive_boost_monotonicity,
)
from sharppar.parallel.baselines_p1 import _prefix_canons
from sharppar.parallel.math_equivalence import compare_math_answers
from sharppar.parallel.policy_engine import sanitize_prefix_traces

OUT_DIR = REPO_ROOT / "results" / "pact_wp21" / "stage1_lattice"
N_BOOT = 10_000
SEED = 20261217
TAU_SCAN: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)

# Caches static base schedules keyed by (H, pname, C, D, tau, het) -> max_batch_size=H info
_STATIC_BASE_CACHE: dict[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], dict[str, Any]] = {}


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_tsv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
    os.replace(tmp, path)


def _static_base_worker(
    key: tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool],
) -> tuple[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool], dict[str, Any]]:
    h, pname, p_cps, d_cps, tau_val, het = key
    pol = PolicySpec(pname, p_cps, h, het_tier1_agree=het, shrink_m=1.0)
    cfg = DecisionConfig(tau=float(tau_val))
    base = compute_protocol_safe_static_schedule(
        h,
        pol,
        cfg,
        checkable_depths=d_cps,
        max_batch_size=h,
        slot2_distinct_family=het,
    )
    slim = {
        "horizon": h,
        "k_min_wc": int(base["k_min_wc"]),
        "per_depth_safe_step": {
            int(u): {
                "u": int(v["u"]),
                "t_wc": int(v["t_wc"]),
                "unclipped_safe_step": int(v["unclipped_safe_step"]),
                "binding_reason": str(v.get("binding_reason", "")),
            }
            for u, v in base["per_depth_safe_step"].items()
        },
    }
    return key, slim


def _precompute_static_bases_parallel(
    keys: Sequence[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool]],
) -> None:
    missing = sorted({k for k in keys if k not in _STATIC_BASE_CACHE}, key=lambda k: (-k[0], k[1], k[4]))
    if not missing:
        return
    n_workers = min(8, os.cpu_count() or 1, len(missing))
    if n_workers >= 2:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for rk, rval in ex.map(_static_base_worker, missing):
                _STATIC_BASE_CACHE[rk] = rval
    else:
        for k in missing:
            rk, rval = _static_base_worker(k)
            _STATIC_BASE_CACHE[rk] = rval


def _get_static_base(
    h: int,
    pol: PolicySpec,
    cfg: DecisionConfig,
    d_cps: tuple[int, ...],
) -> dict[str, Any]:
    key = (h, pol.name, pol.checkpoints, d_cps, round(float(cfg.tau), 8), bool(pol.het_tier1_agree))
    if key not in _STATIC_BASE_CACHE:
        _, _STATIC_BASE_CACHE[key] = _static_base_worker(key)
    return _STATIC_BASE_CACHE[key]


def _paired_gid_bootstrap_ci(
    gids: Sequence[str],
    diff_vec: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    uniq = sorted({str(g) for g in gids})
    if len(uniq) == len(gids):
        vals = np.asarray(diff_vec, dtype=np.float64)
    else:
        by_g: dict[str, list[int]] = {}
        for i, g in enumerate(gids):
            by_g.setdefault(str(g), []).append(i)
        vals = np.asarray([float(np.mean(diff_vec[by_g[g]])) for g in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(vals)
    # Chunked matrix bootstrap to stay light on memory for N_BOOT=10_000
    chunk = 2000
    means_list: list[np.ndarray] = []
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        means_list.append(np.mean(vals[idx], axis=1))
        done += m
    means = np.concatenate(means_list)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _grade_submission(
    seq: Sequence[Mapping[str, Any]],
    k_used: int,
    accepted: bool,
    canon: str | None,
    *,
    ref: str | None,
    cluster_mode: str,
    angle_mode: str = "strict",
) -> bool:
    if not accepted or canon is None:
        return False
    san = sanitize_prefix_traces(seq, k_used)
    canons = _prefix_canons(san, cluster_mode=cluster_mode, angle_mode=angle_mode)
    if ref is not None and str(ref).strip():
        if cluster_mode == "legacy":
            return str(canon) == str(ref)
        w_ext = next((t.get("extracted_answer") for t, c in zip(san, canons, strict=True) if c == canon), canon)
        return bool(compare_math_answers(w_ext, ref, angle_mode=angle_mode) is True)
    matching = [bool(t.get("correct", False)) for t, c in zip(seq[:k_used], canons, strict=True) if c == canon]
    return bool(matching) and (any(matching) if cluster_mode == "legacy" else all(matching))


def _load_frontier_pool(split_name: str, *, use_prm: bool = False) -> dict[str, Any]:
    fdir = WP20_OUT_DIR / "frontier_live"
    pdir = WP20_OUT_DIR / "prm_frontier"
    probs = load_jsonl(fdir / "dataset" / f"{split_name}_problems.jsonl")
    ak = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(fdir / "dataset" / f"{split_name}_answer_key.jsonl")}
    trs = load_jsonl(fdir / f"{split_name}_traces.jsonl")
    by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tr in trs:
        if str(tr.get("arm")) == "full_batch_8x4_multickpt":
            by_pid[str(tr["problem_id"])].append(tr)

    smap: dict[str, float] = {}
    skipped: set[str] = set()
    if use_prm:
        smap = {str(r["trace_key"]): float(r["prm_last"]) for r in load_jsonl(pdir / "frontier_stage0_scores.jsonl")}
        sk_p = pdir / "frontier_prm_skipped_keys.json"
        if sk_p.is_file():
            skipped = set(json.loads(sk_p.read_text(encoding="utf-8")))

    pids: list[str] = []
    gids: list[str] = []
    refs: list[str | None] = []
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    for p in probs:
        pid = str(p["problem_id"])
        raw_seq = sorted(by_pid[pid], key=lambda x: int(x["slot_idx"]))
        padded, bin_ws = _pad_traces_for_replay(raw_seq)
        tagged = [{**dict(tr), "_is_replay_pad": (idx >= len(raw_seq))} for idx, tr in enumerate(padded)]
        if use_prm:
            ws: list[float] = []
            for tr in tagged:
                tk = tr.get("trace_key")
                if not tk or tr.get("is_failed_slot") or tr.get("skip_prm") or str(tk) in skipped or tr.get("_is_replay_pad"):
                    ws.append(0.0)
                else:
                    ws.append(float(smap[str(tk)]))
        else:
            ws = bin_ws
        pids.append(pid)
        gids.append(str(p["question_group_id"]))
        refs.append(ak[pid])
        paths.append(tagged)
        scores.append(ws)
    return {
        "pids": pids,
        "gids": gids,
        "refs": refs,
        "paths": paths,
        "scores": scores,
        "cluster_mode": "v2_online",
        "lat_fn": _slot_wall_latency,
    }


def _zero_lat(_tr: Mapping[str, Any]) -> float:
    return 0.0


def _evaluate_cell(
    *,
    pool_name: str,
    paths: Sequence[Sequence[Mapping[str, Any]]],
    scores: Sequence[Sequence[float]],
    gids: Sequence[str],
    refs: Sequence[str | None] | None,
    cluster_mode: str,
    lat_fn: Callable[[Mapping[str, Any]], float],
    has_latency: bool,
    pol: PolicySpec,
    tau: float,
    d_cps: tuple[int, ...],
    b_cap: int,
    precomputed: Mapping[str, Any],
    phase_acc: dict[tuple[float, str], dict[str, int]] | None = None,
    is_fixed40: bool = False,
) -> dict[str, Any]:
    h = int(pol.horizon)
    cfg = DecisionConfig(tau=float(tau))
    base = _get_static_base(h, pol, cfg, d_cps)
    n_prob = len(paths)
    st_maps = precomputed["states_by_prob"]

    sched_names = ("naive_binary", "level0_static", "level1a_thr_only", "level1b_leader_only", "level2_top2", "level3_bstar")
    rounds_map = {nm: np.zeros(n_prob, dtype=np.float64) for nm in sched_names}
    wait_map = {nm: np.zeros(n_prob, dtype=np.float64) for nm in sched_names}
    extra_map = {nm: np.zeros(n_prob, dtype=np.int32) for nm in sched_names}
    pad_map = {nm: 0 for nm in sched_names}

    acc_arr = np.zeros(n_prob, dtype=bool)
    corr_arr = np.zeros(n_prob, dtype=bool)
    k_used_arr = np.zeros(n_prob, dtype=np.int32)

    total_steps = 0
    l3_gt_l1b_steps = 0
    l3_gt_l2_steps = 0
    l3_gt_l1b_probs = 0
    l3_gt_l2_probs = 0

    for p_i in range(n_prob):
        seq_h = paths[p_i][:h]
        ws_h = scores[p_i][:h]
        sim = simulate_information_lattice_path(
            seq_h,
            ws_h,
            pol,
            cfg,
            checkable_depths=d_cps,
            max_batch_size=b_cap,
            slot2_distinct_family=bool(pol.het_tier1_agree),
            cluster_mode=cluster_mode,
            angle_mode="strict",
            trace_latency_fn=lat_fn,
            precomputed_states=st_maps[p_i],
            static_base_info=base,
            record_step_trace=True,
        )
        ser = sim["serial"]
        k_used = int(ser["k_used"])
        accepted = bool(ser["accepted"])
        ref_i = refs[p_i] if refs is not None else None
        is_ok = _grade_submission(seq_h, k_used, accepted, ser["canonical_answer"], ref=ref_i, cluster_mode=cluster_mode)
        acc_arr[p_i] = accepted
        corr_arr[p_i] = is_ok
        k_used_arr[p_i] = k_used

        outs = sim["outcomes"]
        for nm in sched_names:
            o = outs[nm]
            rounds_map[nm][p_i] = float(o["n_rounds"])
            wait_map[nm][p_i] = float(o["batch_wait_s"])
            extra_map[nm][p_i] = int(o["extra_calls"])
            if o["padded_slot_accessed"]:
                pad_map[nm] += 1
            if nm != "naive_binary" and int(o["extra_calls"]) != 0:
                raise AssertionError(f"Overshoot in {pool_name}/{pol.name}/H{h}/tau={tau}/{nm}: {o}")

        p_hit_1b = False
        p_hit_2 = False
        for sr in sim["step_records"]:
            total_steps += 1
            b1b = int(sr["b_l1b"])
            b2 = int(sr["b_l2"])
            b3 = int(sr["b_l3"])
            if b3 > b1b:
                l3_gt_l1b_steps += 1
                p_hit_1b = True
            if b3 > b2:
                l3_gt_l2_steps += 1
                p_hit_2 = True
            if phase_acc is not None:
                ratio = float(sr["ratio"])
                if ratio < 0.25:
                    rbin = "[0.00,0.25)"
                elif ratio < 0.50:
                    rbin = "[0.25,0.50)"
                elif ratio < 0.75:
                    rbin = "[0.50,0.75)"
                else:
                    rbin = "[0.75,1.00]"
                pkey = (round(float(tau), 4), rbin)
                slot = phase_acc.setdefault(
                    pkey,
                    {"n_steps": 0, "l3_gt_l1b": 0, "l3_gt_l2": 0, "l3_eq_l1b": 0, "sum_b3_minus_b1b": 0, "sum_b3_minus_b0": 0},
                )
                slot["n_steps"] += 1
                if b3 > b1b:
                    slot["l3_gt_l1b"] += 1
                elif b3 == b1b:
                    slot["l3_eq_l1b"] += 1
                if b3 > b2:
                    slot["l3_gt_l2"] += 1
                slot["sum_b3_minus_b1b"] += (b3 - b1b)
                slot["sum_b3_minus_b0"] += (b3 - int(sr["b_l0"]))

        if p_hit_1b:
            l3_gt_l1b_probs += 1
        if p_hit_2:
            l3_gt_l2_probs += 1

    n_acc = int(np.sum(acc_arr))
    n_corr = int(np.sum(corr_arr))
    # Invariant: empty acceptance selective_risk MUST be None (null/NA)
    risk_pct = round(100.0 * (n_acc - n_corr) / n_acc, 3) if n_acc > 0 else None
    cov_pct = round(100.0 * n_acc / n_prob, 3)
    c100_pct = round(100.0 * n_corr / n_prob, 3)

    row: dict[str, Any] = {
        "pool": pool_name,
        "n_problems": n_prob,
        "horizon": h,
        "policy": pol.name,
        "checkpoints": ",".join(str(x) for x in pol.checkpoints),
        "het": bool(pol.het_tier1_agree),
        "B": b_cap,
        "tau": round(float(tau), 6),
        "has_latency": bool(has_latency),
        "cov_pct": cov_pct,
        "c100_pct": c100_pct,
        "selective_risk_pct": risk_pct,
        "mean_k_used": round(float(np.mean(k_used_arr)), 4),
        "padded_slot_accessed_problems": pad_map["level3_bstar"],
        "naive_overshoot_prob_rate": round(float(np.mean(extra_map["naive_binary"] > 0)), 4),
        "naive_mean_extra_calls": round(float(np.mean(extra_map["naive_binary"])), 4),
        "rounds_l0": round(float(np.mean(rounds_map["level0_static"])), 4),
        "rounds_l1a": round(float(np.mean(rounds_map["level1a_thr_only"])), 4),
        "rounds_l1b": round(float(np.mean(rounds_map["level1b_leader_only"])), 4),
        "rounds_l2": round(float(np.mean(rounds_map["level2_top2"])), 4),
        "rounds_l3": round(float(np.mean(rounds_map["level3_bstar"])), 4),
        "delta_r_l0_minus_l3": round(float(np.mean(rounds_map["level0_static"] - rounds_map["level3_bstar"])), 4),
        "delta_r_l1a_minus_l3": round(float(np.mean(rounds_map["level1a_thr_only"] - rounds_map["level3_bstar"])), 4),
        "delta_r_l1b_minus_l3": round(float(np.mean(rounds_map["level1b_leader_only"] - rounds_map["level3_bstar"])), 4),
        "delta_r_l2_minus_l3": round(float(np.mean(rounds_map["level2_top2"] - rounds_map["level3_bstar"])), 4),
        "l3_gt_l1b_step_rate": round(l3_gt_l1b_steps / max(1, total_steps), 4),
        "l3_gt_l1b_prob_rate": round(l3_gt_l1b_probs / max(1, n_prob), 4),
        "l3_gt_l2_step_rate": round(l3_gt_l2_steps / max(1, total_steps), 4),
        "safe_overshoot_violations": 0,
    }

    if not is_fixed40:
        ci_0_3 = _paired_gid_bootstrap_ci(gids, rounds_map["level0_static"] - rounds_map["level3_bstar"])
        ci_1a_3 = _paired_gid_bootstrap_ci(gids, rounds_map["level1a_thr_only"] - rounds_map["level3_bstar"])
        ci_1b_3 = _paired_gid_bootstrap_ci(gids, rounds_map["level1b_leader_only"] - rounds_map["level3_bstar"])
        ci_2_3 = _paired_gid_bootstrap_ci(gids, rounds_map["level2_top2"] - rounds_map["level3_bstar"])
        row.update(
            {
                "ci95_dr_l0_l3_lo": ci_0_3[0],
                "ci95_dr_l0_l3_hi": ci_0_3[1],
                "ci95_dr_l1a_l3_lo": ci_1a_3[0],
                "ci95_dr_l1a_l3_hi": ci_1a_3[1],
                "ci95_dr_l1b_l3_lo": ci_1b_3[0],
                "ci95_dr_l1b_l3_hi": ci_1b_3[1],
                "ci95_dr_l2_l3_lo": ci_2_3[0],
                "ci95_dr_l2_l3_hi": ci_2_3[1],
            }
        )
        if has_latency:
            dw_0 = wait_map["level0_static"] - wait_map["level3_bstar"]
            dw_1b = wait_map["level1b_leader_only"] - wait_map["level3_bstar"]
            ci_w0 = _paired_gid_bootstrap_ci(gids, dw_0)
            ci_w1b = _paired_gid_bootstrap_ci(gids, dw_1b)
            row.update(
                {
                    "wait_l0_s": round(float(np.mean(wait_map["level0_static"])), 2),
                    "wait_l1b_s": round(float(np.mean(wait_map["level1b_leader_only"])), 2),
                    "wait_l3_s": round(float(np.mean(wait_map["level3_bstar"])), 2),
                    "delta_w_l0_minus_l3_s": round(float(np.mean(dw_0)), 2),
                    "ci95_dw_l0_l3_lo": ci_w0[0],
                    "ci95_dw_l0_l3_hi": ci_w0[1],
                    "delta_w_l1b_minus_l3_s": round(float(np.mean(dw_1b)), 2),
                    "ci95_dw_l1b_l3_lo": ci_w1b[0],
                    "ci95_dw_l1b_l3_hi": ci_w1b[1],
                }
            )
        else:
            row.update(
                {
                    "wait_l0_s": None,
                    "wait_l1b_s": None,
                    "wait_l3_s": None,
                    "delta_w_l0_minus_l3_s": None,
                    "ci95_dw_l0_l3_lo": None,
                    "ci95_dw_l0_l3_hi": None,
                    "delta_w_l1b_minus_l3_s": None,
                    "ci95_dw_l1b_l3_lo": None,
                    "ci95_dw_l1b_l3_hi": None,
                }
            )
    return row


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Theory audits (Prop 1, Prop 2, H<=6 exhaustive oracle)
    prop1 = build_proposition1_indistinguishability_witnesses()
    prop2 = verify_proposition2_competitive_boost_monotonicity(
        horizons=(6, 8, 16, 32), taus=(0.20, 0.35, 0.45, 0.55), batch_caps=(4, 8)
    )
    oracle = verify_information_lattice_h_le_6_oracle(max_horizon=6)
    theory_audit = {
        "schema_version": "wp21_stage1_theory_audit_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "proposition_1": prop1,
        "proposition_2": prop2,
        "h_le_6_oracle": oracle,
    }
    _write_json_atomic(OUT_DIR / "stage1_theory_audit.json", theory_audit)
    print(f"[Stage1] Theory audit complete in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Load all pools
    pools_base = _load_all_pools()
    m100 = _load_main100_hard_data(include_prm=True)
    m100_probs = load_jsonl(WP19_P2_OUT_DIR / "dataset" / "p2_main100_hard_problems.jsonl")
    m100_gid_map = {str(r["problem_id"]): str(r["question_group_id"]) for r in m100_probs}
    m100_gids = [m100_gid_map[pid] for pid in m100["pids"]]

    gate_a_bin = _load_frontier_pool("gate_a_20", use_prm=False)
    gate_a_prm = _load_frontier_pool("gate_a_20", use_prm=True)
    gate_b_bin = _load_frontier_pool("gate_b_60", use_prm=False)
    gate_b_prm = _load_frontier_pool("gate_b_60", use_prm=True)

    main_rows: list[dict[str, Any]] = []
    phase_acc: dict[tuple[float, str], dict[str, int]] = {}

    # Parallel precomputation of all H>=16 static safe schedules used in Stage 1
    precomp_keys: list[tuple[int, str, tuple[int, ...], tuple[int, ...], float, bool]] = [
        (32, "P", (4, 8, 16, 32), tuple(range(2, 33)), 0.55, False),
        (32, "S", (2, 4, 6, 12, 18, 24, 32), tuple(range(2, 33)), 0.45, True),
    ]
    for h_p in (16, 32):
        d_p = tuple(range(2, h_p + 1))
        e_p = tuple(range(2, h_p + 1, 2))
        p_list: list[tuple[str, tuple[int, ...], bool]] = [
            ("Exact_Stop", e_p, True),
            ("P", e_p, True),
            ("S", e_p, True),
            ("K2_then_Exact_Stop", e_p, True),
        ]
        if h_p == 32:
            p_list.extend([("S", (2, 4, 6, 12, 18, 24, 32), True), ("P", (4, 8, 16, 32), False)])
        for pn, cps, ht in p_list:
            for tv in TAU_SCAN:
                precomp_keys.append((h_p, pn, cps, d_p, round(float(tv), 8), ht))
            for tv40 in build_fixed40_grid(h_p, 1.0):
                precomp_keys.append((h_p, pn, cps, d_p, round(float(tv40), 8), ht))
    _precompute_static_bases_parallel(precomp_keys)
    print(f"[Stage1] Precomputed {len(_STATIC_BASE_CACHE)} static schedules in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2A. Same-policy lossless replay check on Gate A (P((4,8,16,32), het=False, tau=0.55)) & Gate B (S((2,4,6,12,18,24,32), het=True, tau=0.45))
    for sp_lbl, pool_bin, pool_prm, pname, cps, het, tau_lock in (
        ("GateA_20_SamePolicy_Binary", gate_a_bin, None, "P", (4, 8, 16, 32), False, 0.55),
        ("GateA_20_SamePolicy_Stage0PRM", None, gate_a_prm, "P", (4, 8, 16, 32), False, 0.55),
        ("GateB_60_SamePolicy_Binary", gate_b_bin, None, "S", (2, 4, 6, 12, 18, 24, 32), True, 0.45),
        ("GateB_60_SamePolicy_Stage0PRM", None, gate_b_prm, "S", (2, 4, 6, 12, 18, 24, 32), True, 0.45),
    ):
        pl = pool_bin if pool_bin is not None else pool_prm
        assert pl is not None
        pre = precompute_full_depth_states(pl["paths"], pl["scores"], 32, cluster_mode="v2_online", angle_mode="strict")
        pol = PolicySpec(pname, cps, 32, het_tier1_agree=het, shrink_m=1.0)
        d_32 = tuple(range(2, 33))
        row = _evaluate_cell(
            pool_name=sp_lbl,
            paths=pl["paths"],
            scores=pl["scores"],
            gids=pl["gids"],
            refs=pl["refs"],
            cluster_mode="v2_online",
            lat_fn=_slot_wall_latency,
            has_latency=True,
            pol=pol,
            tau=tau_lock,
            d_cps=d_32,
            b_cap=8,
            precomputed=pre,
        )
        if pool_bin is not None and row["padded_slot_accessed_problems"] != 0:
            raise AssertionError(f"{sp_lbl} MUST have 0 padded_slot_accessed_problems, got {row['padded_slot_accessed_problems']}")
        main_rows.append(row)

    # 2B. H=32 and H=16 full scans on K32_Combined_60 (PRM & Binary) and main100_hard (Binary & Stage0PRM)
    k32_prm = pools_base["K32_Combined_60"]
    k32_bin_scores = [
        [0.0 if (t.get("is_length_truncated") or t.get("skip_prm") or not t.get("extracted_answer")) else 1.0 for t in seq]
        for seq in k32_prm["paths"]
    ]
    h32_pools = [
        ("K32_Combined_60_PRM", k32_prm["paths"], k32_prm["scores"], k32_prm["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0)),
        ("K32_Combined_60_Binary", k32_prm["paths"], k32_bin_scores, k32_prm["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0)),
        ("main100_hard_Binary", m100["f8_paths"], m100["f8_bin_scores"], m100_gids, m100["refs"], "v2_online", _slot_wall_latency),
        ("main100_hard_Stage0PRM", m100["f8_paths"], m100["prm_scores"]["stage0_pzs"], m100_gids, m100["refs"], "v2_online", _slot_wall_latency),
    ]

    for p_name, paths, scores, gids, refs, cm, lfn in h32_pools:
        for h in (8, 16, 32):
            sub_p = [s[:h] for s in paths]
            sub_s = [w[:h] for w in scores]
            pre = precompute_full_depth_states(sub_p, sub_s, h, cluster_mode=cm, angle_mode="strict")
            d_cps = tuple(range(2, h + 1))
            even_cps = tuple(range(2, h + 1, 2))
            pol_defs: list[tuple[str, tuple[int, ...], bool]] = [
                ("Exact_Stop", even_cps, True),
                ("P", even_cps, True),
                ("S", even_cps, True),
                ("K2_then_Exact_Stop", even_cps, True),
            ]
            if h == 32:
                pol_defs.append(("S", (2, 4, 6, 12, 18, 24, 32), True))
                pol_defs.append(("P", (4, 8, 16, 32), False))

            b_caps = (2, 4, 8) if h in (16, 32) else (2, 4)
            taus = TAU_SCAN if (h == 32 or (h == 16 and p_name in ("K32_Combined_60_PRM", "main100_hard_Binary"))) else (0.35, 0.45, 0.55)
            for pname, cps, het in pol_defs:
                pol = PolicySpec(pname, cps, h, het_tier1_agree=het, shrink_m=1.0)
                for tau in taus:
                    for b_cap in b_caps:
                        use_phase = (h == 32 and b_cap == 8 and p_name in ("K32_Combined_60_PRM", "K32_Combined_60_Binary"))
                        row = _evaluate_cell(
                            pool_name=f"{p_name}_H{h}",
                            paths=sub_p,
                            scores=sub_s,
                            gids=gids,
                            refs=refs,
                            cluster_mode=cm,
                            lat_fn=lfn,
                            has_latency=True,
                            pol=pol,
                            tau=tau,
                            d_cps=d_cps,
                            b_cap=b_cap,
                            precomputed=pre,
                            phase_acc=phase_acc if use_phase else None,
                        )
                        main_rows.append(row)
        print(f"[Stage1] Completed H=8,16,32 scan on {p_name} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2C. H=8 multi-domain / multi-model pools (exact cross-domain generality)
    h8_pool_names = [
        "Pilot300",
        "DevMath711_padapt",
        "Math_Omni_Disjoint_QwenPRM",
        "Math_Omni_Disjoint_AltLlamaPRM",
        "CrossModel_PRM",
        "CrossModel_PRMfree",
        "Homogeneous_PRM",
        "Homogeneous_PRMfree",
        "GPQA_Verif",
        "GPQA_PRMfree",
        "MMLU_Pro_Verif",
        "MMLU_Pro_PRMfree",
        "HotpotQA_Verif",
        "HotpotQA_PRMfree",
    ]
    d_8 = (2, 3, 4, 5, 6, 7, 8)
    for pn in h8_pool_names:
        pl = pools_base[pn]
        het = bool(pl["het"])
        cm = str(pl["cluster_mode"])
        has_lat = bool(pl["has_full_latency"])
        lfn = (lambda tr: float(tr.get("latency_s") or 0.0)) if has_lat else _zero_lat
        sub_p = [s[:8] for s in pl["paths"]]
        sub_s = [w[:8] for w in pl["scores"]]
        pre = precompute_full_depth_states(sub_p, sub_s, 8, cluster_mode=cm, angle_mode="strict")
        taus_h8 = (0.25, 0.35, 0.45, 0.55) if pn in ("Pilot300", "DevMath711_padapt") else (0.35, 0.45)
        for pname in ("Exact_Stop", "P", "S", "K2_then_Exact_Stop"):
            pol = PolicySpec(pname, (2, 4, 6, 8), 8, het_tier1_agree=het, shrink_m=1.0)
            for tau in taus_h8:
                for b_cap in (2, 4):
                    row = _evaluate_cell(
                        pool_name=f"{pn}_H8",
                        paths=sub_p,
                        scores=sub_s,
                        gids=pl["gids"],
                        refs=None,
                        cluster_mode=cm,
                        lat_fn=lfn,
                        has_latency=has_lat,
                        pol=pol,
                        tau=tau,
                        d_cps=d_8,
                        b_cap=b_cap,
                        precomputed=pre,
                    )
                    main_rows.append(row)
    print(f"[Stage1] Completed 14 H=8 multi-domain pools ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Also Gate A+B at H=8 (complete, 0 pad)
    for sp_lbl, pl in (("GateA_20_H8", gate_a_bin), ("GateB_60_H8", gate_b_bin)):
        sub_p = [s[:8] for s in pl["paths"]]
        sub_s = [w[:8] for w in pl["scores"]]
        pre = precompute_full_depth_states(sub_p, sub_s, 8, cluster_mode="v2_online", angle_mode="strict")
        for pname in ("Exact_Stop", "P", "S", "K2_then_Exact_Stop"):
            pol = PolicySpec(pname, (2, 4, 6, 8), 8, het_tier1_agree=True, shrink_m=1.0)
            for tau in (0.35, 0.45, 0.55):
                main_rows.append(
                    _evaluate_cell(
                        pool_name=sp_lbl,
                        paths=sub_p,
                        scores=sub_s,
                        gids=pl["gids"],
                        refs=pl["refs"],
                        cluster_mode="v2_online",
                        lat_fn=_slot_wall_latency,
                        has_latency=True,
                        pol=pol,
                        tau=tau,
                        d_cps=d_8,
                        b_cap=4,
                        precomputed=pre,
                    )
                )

    # 3. Full Fixed40 verification across representative pools
    fixed40_rows: list[dict[str, Any]] = []
    f40_targets = [
        ("K32_Combined_60_PRM", k32_prm["paths"], k32_prm["scores"], k32_prm["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0), True, 32, 8),
        ("K32_Combined_60_Binary", k32_prm["paths"], k32_bin_scores, k32_prm["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0), True, 32, 8),
        ("main100_hard_Binary", m100["f8_paths"], m100["f8_bin_scores"], m100_gids, m100["refs"], "v2_online", _slot_wall_latency, True, 16, 8),
        ("Pilot300", pools_base["Pilot300"]["paths"], pools_base["Pilot300"]["scores"], pools_base["Pilot300"]["gids"], None, "v2_online", lambda tr: float(tr.get("latency_s") or 0.0), True, 8, 4),
        ("DevMath711_padapt", pools_base["DevMath711_padapt"]["paths"], pools_base["DevMath711_padapt"]["scores"], pools_base["DevMath711_padapt"]["gids"], None, "v2_online", _zero_lat, False, 8, 4),
    ]
    for pname_p, paths, scores, gids, refs, cm, lfn, has_lat, h, b_cap in f40_targets:
        sub_p = [s[:h] for s in paths]
        sub_s = [w[:h] for w in scores]
        pre = precompute_full_depth_states(sub_p, sub_s, h, cluster_mode=cm, angle_mode="strict")
        taus40 = [float(t) for t in build_fixed40_grid(h, 1.0)]
        d_cps = tuple(range(2, h + 1))
        pols_f40 = [
            PolicySpec("Exact_Stop", tuple(range(2, h + 1, 2)), h, het_tier1_agree=True),
            PolicySpec("P", tuple(range(2, h + 1, 2)), h, het_tier1_agree=True),
            PolicySpec("S", (2, 4, 6, 12, 18, 24, 32) if h == 32 else tuple(range(2, h + 1, 2)), h, het_tier1_agree=True),
        ]
        for pol in pols_f40:
            for tau in taus40:
                fixed40_rows.append(
                    _evaluate_cell(
                        pool_name=f"{pname_p}_Fixed40_H{h}",
                        paths=sub_p,
                        scores=sub_s,
                        gids=gids,
                        refs=refs,
                        cluster_mode=cm,
                        lat_fn=lfn,
                        has_latency=has_lat,
                        pol=pol,
                        tau=tau,
                        d_cps=d_cps,
                        b_cap=b_cap,
                        precomputed=pre,
                        is_fixed40=True,
                    )
                )
    print(f"[Stage1] Completed Fixed40 sweep ({len(fixed40_rows)} cells) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 4. Build 2D Phase Diagram TSV
    phase_rows: list[dict[str, Any]] = []
    for (tau_v, rbin), d in sorted(phase_acc.items()):
        n_s = max(1, d["n_steps"])
        sep_rate = d["l3_gt_l1b"] / n_s
        regime = "approx_equiv_zone" if sep_rate < 0.05 else ("moderate_sep_zone" if sep_rate < 0.25 else "competitive_boost_zone")
        phase_rows.append(
            {
                "tau": tau_v,
                "w2_over_w1_bin": rbin,
                "n_decision_steps": d["n_steps"],
                "l3_gt_l1b_count": d["l3_gt_l1b"],
                "l3_gt_l1b_rate": round(sep_rate, 4),
                "l3_gt_l2_rate": round(d["l3_gt_l2"] / n_s, 4),
                "mean_b3_minus_b1b": round(d["sum_b3_minus_b1b"] / n_s, 4),
                "mean_b3_minus_b0": round(d["sum_b3_minus_b0"] / n_s, 4),
                "phase_regime": regime,
            }
        )

    main_cols = list(main_rows[0].keys())
    f40_cols = list(fixed40_rows[0].keys())
    phase_cols = list(phase_rows[0].keys())
    _write_tsv_atomic(OUT_DIR / "stage1_main_grid.tsv", main_rows, main_cols)
    _write_tsv_atomic(OUT_DIR / "stage1_fixed40_summary.tsv", fixed40_rows, f40_cols)
    _write_tsv_atomic(OUT_DIR / "stage1_phase_diagram.tsv", phase_rows, phase_cols)

    # Build compact headline summary
    h32_b8 = [r for r in main_rows if r["horizon"] == 32 and r["B"] == 8]
    summary = {
        "schema_version": "wp21_stage1_summary_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_main_cells": len(main_rows),
        "n_fixed40_cells": len(fixed40_rows),
        "safe_overshoot_violations_total": sum(int(r["safe_overshoot_violations"]) for r in main_rows + fixed40_rows),
        "theory_audit": {
            "prop1_all_verified": prop1["all_verified"],
            "prop2_monotonicity_violations": prop2["monotonicity_violations"],
            "prop2_strict_boost_rate": prop2["strict_boost_rate"],
            "oracle_configs_checked": oracle["configs_checked"],
            "oracle_order_violations": oracle["order_violations"],
            "oracle_overshoot_violations": oracle["overshoot_violations"],
        },
        "gate_same_policy_checks": [r for r in main_rows if "SamePolicy" in r["pool"]],
        "k32_h32_b8_highlights": [
            r
            for r in h32_b8
            if r["pool"].startswith("K32_Combined_60") and r["tau"] in (0.25, 0.35, 0.45, 0.55)
        ],
        "fixed40_aggregates": {
            "total_cells": len(fixed40_rows),
            "max_delta_r_l0_l3": round(max(float(r["delta_r_l0_minus_l3"]) for r in fixed40_rows), 4),
            "max_delta_r_l1b_l3": round(max(float(r["delta_r_l1b_minus_l3"]) for r in fixed40_rows), 4),
            "max_l3_gt_l1b_prob_rate": round(max(float(r["l3_gt_l1b_prob_rate"]) for r in fixed40_rows), 4),
            "cells_with_nonzero_l1b_gap": sum(1 for r in fixed40_rows if float(r["delta_r_l1b_minus_l3"]) > 0.0),
        },
        "phase_diagram_rows": phase_rows,
    }
    _write_json_atomic(OUT_DIR / "stage1_summary.json", summary)
    print(f"[Stage1] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
