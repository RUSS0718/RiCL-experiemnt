"""P0 Complete Verification Suite: Iso-Cost Frontiers vs RISC, Orthogonal 2x2/2x3 Ablations,
Exact Algebraic Futility Pruning Verification, Fresh2025 Check, and Hard-201 Preregistration Lock.

Reads cached pools/scores only (0 API / 0 GPU; strictly preserves ``src/`` and ``results/track2-frozen200/``).
Outputs to ``results/pact_p0_frontier/``:
  - ``PACT_P0_FRONTIER_REPORT.md``
  - ``pact_p0_frontier_report.json``
  - ``preregistration_lock_certified_pact.json`` (fitted & selected strictly on ``Hard-201``)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import datetime as dt
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from ricl_experiment.pact.evaluation import _summarize_bootstrap_diff
from scripts.run_pact_stage0_redteam import (
    _clopper_pearson_upper_cached,
    _eval_risc_fixed_k,
    _fmt_ci,
    _fmt_num,
    _group_bootstrap_weights_from_gids,
    _load_all_redteam_datasets,
    _split_group_ids_50_50,
)
from scripts.run_pact_upgrade_suite import _score_fn_from_map

OUT_DIR = REPO_ROOT / "results" / "pact_p0_frontier"
CKPT_DIR = REPO_ROOT / "results" / "wodag_v2_checkpoints" / "lora_full310_ep1"
NO_A25_CKPT_DIR = REPO_ROOT / "results" / "wodag_v2_checkpoints" / "lora_no_a25_ep1"

ALL_8_DATASETS: tuple[str, ...] = (
    "Hard-201",
    "BeyondAIME-100",
    "BlindDeepMath-100",
    "frozen200",
    "DS_GLM_frozen200",
    "fresh2025",
    "GPQA-Diamond",
    "Blind2026-90",
)
EXTERNAL_7_DATASETS: tuple[str, ...] = tuple(d for d in ALL_8_DATASETS if d != "Hard-201")
RISK_ALPHAS_P0: tuple[float, ...] = (0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20)
RISK_ALPHAS_ABL: tuple[float, ...] = (0.05, 0.10, 0.15)
RISK_ALPHAS_SEL: tuple[float, ...] = (0.05, 0.08, 0.10, 0.15)
K_LEVELS: tuple[int, ...] = (2, 4, 6, 8)
LTT_DELTA: float = 0.10
MAX_GRID_POINTS: int = 40


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Prefix Cache Across K in {2, 4, 6, 8}
# ---------------------------------------------------------------------------


def _extract_k_stats(k_traces: list[dict[str, Any]], sfn: Any) -> tuple[Any, float, float, int, bool, bool, float]:
    """Compute TPCS and RISC_Add summary stats for a prefix slice of size K."""
    ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in k_traces]
    res, tpcs = compute_tpcs_support(k_traces, ws, variant="full_tpcs")
    canons = ensure_canonical_answers(k_traces)
    sum_v_ret = sum(
        max(0.0, min(1.0, float(w)))
        for t, c, w in zip(k_traces, canons, ws)
        if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm"))
    )
    ra_has, ra_corr, ra_conf, tok = _eval_risc_fixed_k(k_traces, sfn, variant="risc_add")
    return res, float(tpcs), float(sum_v_ret), int(tok), bool(ra_has), bool(ra_corr), float(ra_conf)


def _extract_full_prefix_row(a_k4: list[dict[str, Any]], b_k4: list[dict[str, Any]], sfn: Any, *, has_lat: bool) -> dict[str, Any]:
    """Extract all causal sufficient statistics across K in {2, 4, 6, 8} in strict arrival prefix order."""
    interleaved = [a_k4[0], b_k4[0], a_k4[1], b_k4[1], a_k4[2], b_k4[2], a_k4[3], b_k4[3]]
    k2 = interleaved[:2]
    k4 = interleaved[:4]
    k6 = interleaved[:6]
    k8 = interleaved[:8]

    # Tier-1 agreement check (for Decoupled baseline & T1 agreement gate)
    c2 = ensure_canonical_answers(k2)
    ok0 = (not k2[0].get("is_length_truncated")) and (c2[0] is not None) and (not k2[0].get("skip_prm"))
    ok1 = (not k2[1].get("is_length_truncated")) and (c2[1] is not None) and (not k2[1].get("skip_prm"))
    v0 = 0.0 if k2[0].get("skip_prm") else float(sfn(k2[0]))
    v1 = 0.0 if k2[1].get("skip_prm") else float(sfn(k2[1]))
    agree_t1 = bool(ok0 and ok1 and c2[0] == c2[1])
    gate_t1 = bool(agree_t1 and min(v0, v1) >= 0.50)

    # Tier-2 legacy consensus gate (for Decoupled PACT_1Pass baseline)
    c4 = ensure_canonical_answers(k4)
    val4_flags = [(not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm")) for t, c in zip(k4, c4)]
    counts4 = collections.Counter(str(c) for ok, c in zip(val4_flags, c4) if ok)
    if counts4:
        top_ans4, top_cnt4 = counts4.most_common(1)[0]
    else:
        top_ans4, top_cnt4 = None, 0
    if top_ans4 is not None and top_cnt4 >= 3:
        win_vs4 = [float(sfn(t)) for ok, t, c in zip(val4_flags, k4, c4) if ok and str(c) == top_ans4]
        gate_t2 = (sum(win_vs4) / max(1, len(win_vs4))) >= 0.50
    else:
        gate_t2 = False

    row: dict[str, Any] = {
        "agree_t1": agree_t1,
        "gate_t1": gate_t1,
        "gate_t2": gate_t2,
    }
    for k_sz, k_tr in ((2, k2), (4, k4), (6, k6), (8, k8)):
        res, tpcs, sv, tok, ra_has, ra_corr, ra_conf = _extract_k_stats(k_tr, sfn)
        has_ans = res["majority_answer"] is not None
        corr = bool(has_ans and res["majority_correct"])
        row[f"has{k_sz}"] = has_ans
        row[f"corr{k_sz}"] = corr
        row[f"tpcs{k_sz}"] = tpcs
        row[f"sumv{k_sz}"] = sv
        row[f"tok{k_sz}"] = tok
        row[f"ra{k_sz}_has"] = ra_has
        row[f"ra{k_sz}_corr"] = ra_corr
        row[f"ra{k_sz}_conf"] = ra_conf

    # Sequential and parallel latency estimates (reconstructed generation critical path)
    if has_lat:
        la = [float(t.get("latency_s") or 0.0) for t in a_k4]
        lb = [float(t.get("latency_s") or 0.0) for t in b_k4]
        l2 = max(la[0], lb[0])
        l4_seq = l2 + max(la[1], lb[1])
        l6_seq = l4_seq + max(la[2], lb[2])
        l8_from6 = l6_seq + max(la[3], lb[3])
        l8_from4 = l4_seq + max(la[2], lb[2], la[3], lb[3])
        row["lat_par2"] = l2
        row["lat_par4"] = max(la[:2] + lb[:2])
        row["lat_par6"] = max(la[:3] + lb[:3])
        row["lat_par8"] = max(la + lb)
        row["lat_seq2"] = l2
        row["lat_seq4"] = l4_seq
        row["lat_seq6"] = l6_seq
        row["lat_seq8_from4"] = l8_from4
        row["lat_seq8_from6"] = l8_from6
    else:
        for lk in ("lat_par2", "lat_par4", "lat_par6", "lat_par8", "lat_seq2", "lat_seq4", "lat_seq6", "lat_seq8_from4", "lat_seq8_from6"):
            row[lk] = np.nan
    return row


def _build_p0_prefix_cache(ds: dict[str, Any], *, n_perms: int, seed: int) -> dict[str, Any]:
    """Build vectorized (n_perms, n_prob) prefix caches across K in {2, 4, 6, 8}."""
    pids = ds["pids"]
    n_prob = len(pids)
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
    gids = [str(fam_a[p][0]["question_group_id"]) for p in pids]
    has_lat = "latency_s" in fam_a[pids[0]][0]

    shape = (n_perms, n_prob)
    # Build exact dict of numpy arrays cleanly
    cache: dict[str, Any] = {
        "pids": pids,
        "gids": gids,
        "has_lat": has_lat,
        "agree_t1": np.zeros(shape, dtype=bool),
        "gate_t1": np.zeros(shape, dtype=bool),
        "gate_t2": np.zeros(shape, dtype=bool),
    }
    for k in K_LEVELS:
        cache[f"has{k}"] = np.zeros(shape, dtype=bool)
        cache[f"corr{k}"] = np.zeros(shape, dtype=bool)
        cache[f"tpcs{k}"] = np.zeros(shape, dtype=np.float64)
        cache[f"sumv{k}"] = np.zeros(shape, dtype=np.float64)
        cache[f"tok{k}"] = np.zeros(shape, dtype=np.float64)
        cache[f"ra{k}_has"] = np.zeros(shape, dtype=bool)
        cache[f"ra{k}_corr"] = np.zeros(shape, dtype=bool)
        cache[f"ra{k}_conf"] = np.zeros(shape, dtype=np.float64)
    for lk in ("lat_par2", "lat_par4", "lat_par6", "lat_par8", "lat_seq2", "lat_seq4", "lat_seq6", "lat_seq8_from4", "lat_seq8_from6"):
        cache[lk] = np.zeros(shape, dtype=np.float64)

    scalar_keys = [k for k in cache if k not in ("pids", "gids", "has_lat")]
    rng = random.Random(seed)
    for d_i in range(n_perms):
        for p_i, pid in enumerate(pids):
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            row = _extract_full_prefix_row(a_tr[:4], b_tr[:4], sfn, has_lat=has_lat)
            for sk in scalar_keys:
                cache[sk][d_i, p_i] = row[sk]
    return cache


# ---------------------------------------------------------------------------
# Strategy Specification & Unified Vectorized Evaluation / Calibration
# ---------------------------------------------------------------------------


def _build_strategy_specs() -> list[dict[str, Any]]:
    """Define Fixed-K RISC, Decoupled Seq, Coupled 248, Tri-State Certified, and RISC-Add Coupled specs."""
    specs: list[dict[str, Any]] = []
    for k in K_LEVELS:
        specs.append({"name": f"RISC_Add_K{k}", "kind": "fixed_risc_add", "k": k, "m": 0.0})
        specs.append({"name": f"RISC_TPCS_K{k}", "kind": "fixed_risc_tpcs", "k": k, "m": 0.0})
    for m_val in (0.5, 1.0):
        specs.append({"name": f"RISC_TPCS_K4_m{m_val:.1f}", "kind": "fixed_risc_tpcs", "k": 4, "m": m_val})
        specs.append({"name": f"RISC_TPCS_K8_m{m_val:.1f}", "kind": "fixed_risc_tpcs", "k": 8, "m": m_val})

    for m_val in (0.0, 0.5, 1.0):
        specs.append({"name": f"Decoupled_PACT_m{m_val:.1f}", "kind": "decoupled_248", "m": m_val})

    for m_val in (0.0, 0.5, 1.0, 2.0):
        specs.append({"name": f"CertPACT_248_m{m_val:.1f}", "kind": "coupled_248", "m": m_val, "prune": "none"})

    for m_val in (0.5, 1.0, 2.0):
        specs.append({"name": f"CertPACT_Tri248_m{m_val:.1f}", "kind": "coupled_248", "m": m_val, "prune": "cluster"})
    specs.append({"name": "CertPACT_Tri248Strict_m1.0", "kind": "coupled_248", "m": 1.0, "prune": "strict"})

    for m_val in (0.5, 1.0):
        specs.append({"name": f"CertPACT_Tri2468_m{m_val:.1f}", "kind": "coupled_2468", "m": m_val, "prune": "cluster"})
    specs.append({"name": "CertPACT_Tri2468Strict_m1.0", "kind": "coupled_2468", "m": 1.0, "prune": "strict"})

    for m_val in (0.0, 1.0):
        specs.append({"name": f"CertRISCAdd_248_m{m_val:.1f}", "kind": "coupled_risc_add_248", "m": m_val})

    return specs


def _shrink(tpcs: np.ndarray, k: int, m: float) -> np.ndarray:
    return tpcs * (float(k) / (float(k) + float(m)))


def _ub_bound(tpcs: np.ndarray, sumv: np.ndarray, k: int, m: float, mode: str) -> np.ndarray:
    num_base = (float(k) * tpcs) if mode == "cluster" else sumv
    return (num_base + float(8 - k)) / (8.0 + float(m))


def _prepare_strategy_tensors(spec: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """Prepare sliceable (n_perms, n_prob) arrays for any static or sequential policy."""
    kind = spec["kind"]
    shape = c["corr2"].shape
    inf_neg = np.full(shape, -1.0, dtype=np.float64)
    inf_pos = np.full(shape, 2.0, dtype=np.float64)

    if kind in ("fixed_risc_add", "fixed_risc_tpcs"):
        k = int(spec["k"])
        m = float(spec["m"])
        if kind == "fixed_risc_add":
            has = c[f"ra{k}_has"]
            corr = c[f"ra{k}_corr"]
            conf = c[f"ra{k}_conf"]
        else:
            has = c[f"has{k}"]
            corr = c[f"corr{k}"]
            conf = _shrink(c[f"tpcs{k}"], k, m)
        return {
            "mode": "static",
            "score_upper_bound": float(k) / (float(k) + m) if kind == "fixed_risc_tpcs" else 1.0,
            "has": has,
            "corr": corr,
            "conf": conf,
            "tok": c[f"tok{k}"],
            "lat": c[f"lat_par{k}"],
            "k_end": np.full(shape, k, dtype=np.float64),
            "pool_list": [conf[has]],
        }

    if kind == "decoupled_248":
        m = float(spec["m"])
        t1 = c["gate_t1"]
        t2 = (~t1) & c["gate_t2"]
        has = np.where(t1, c["has2"], np.where(t2, c["has4"], c["has8"]))
        corr = np.where(t1, c["corr2"], np.where(t2, c["corr4"], c["corr8"]))
        conf = np.where(t1, _shrink(c["tpcs2"], 2, m), np.where(t2, _shrink(c["tpcs4"], 4, m), _shrink(c["tpcs8"], 8, m)))
        tok = np.where(t1, c["tok2"], np.where(t2, c["tok4"], c["tok8"]))
        lat = np.where(t1, c["lat_seq2"], np.where(t2, c["lat_seq4"], c["lat_seq8_from4"]))
        k_end = np.where(t1, 2.0, np.where(t2, 4.0, 8.0))
        return {
            "mode": "static",
            "score_upper_bound": 8.0 / (8.0 + m),
            "has": has,
            "corr": corr,
            "conf": conf,
            "tok": tok,
            "lat": lat,
            "k_end": k_end,
            "pool_list": [conf[has]],
        }

    if kind == "coupled_risc_add_248":
        m = float(spec["m"])
        can1 = c["agree_t1"] & c["ra2_has"]
        can2 = c["ra4_has"]
        has8 = c["ra8_has"]
        s2 = _shrink(c["ra2_conf"], 2, m)
        s4 = _shrink(c["ra4_conf"], 4, m)
        s8 = _shrink(c["ra8_conf"], 8, m)
        return {
            "mode": "seq248",
            "score_upper_bound": 8.0 / (8.0 + m),
            "can1": can1,
            "s2": s2,
            "y2": c["ra2_corr"],
            "tok2": c["tok2"],
            "lat2": c["lat_seq2"],
            "ub2": inf_pos,
            "can2": can2,
            "s4": s4,
            "y4": c["ra4_corr"],
            "tok4": c["tok4"],
            "lat4": c["lat_seq4"],
            "ub4": inf_pos,
            "has8": has8,
            "s8": s8,
            "y8": c["ra8_corr"],
            "tok8": c["tok8"],
            "lat8": c["lat_seq8_from4"],
            "pool_arrs": [(can1, s2), (can2, s4), (has8, s8)],
        }

    m = float(spec["m"])
    prune = str(spec["prune"])
    can1 = c["agree_t1"] & c["has2"]
    s2 = _shrink(c["tpcs2"], 2, m)
    s4 = _shrink(c["tpcs4"], 4, m)
    s6 = _shrink(c["tpcs6"], 6, m)
    s8 = _shrink(c["tpcs8"], 8, m)
    ub2 = inf_pos if prune == "none" else _ub_bound(c["tpcs2"], c["sumv2"], 2, m, prune)
    ub4 = inf_pos if prune == "none" else _ub_bound(c["tpcs4"], c["sumv4"], 4, m, prune)
    ub6 = inf_pos if prune == "none" else _ub_bound(c["tpcs6"], c["sumv6"], 6, m, prune)

    if kind == "coupled_248":
        return {
            "mode": "seq248",
            "score_upper_bound": 8.0 / (8.0 + m),
            "can1": can1,
            "s2": s2,
            "y2": c["corr2"],
            "tok2": c["tok2"],
            "lat2": c["lat_seq2"],
            "ub2": ub2,
            "can2": c["has4"],
            "s4": s4,
            "y4": c["corr4"],
            "tok4": c["tok4"],
            "lat4": c["lat_seq4"],
            "ub4": ub4,
            "has8": c["has8"],
            "s8": s8,
            "y8": c["corr8"],
            "tok8": c["tok8"],
            "lat8": c["lat_seq8_from4"],
            "pool_arrs": [(can1, s2), (c["has4"], s4), (c["has8"], s8)],
        }

    if kind == "coupled_2468":
        return {
            "mode": "seq2468",
            "score_upper_bound": 8.0 / (8.0 + m),
            "can1": can1,
            "s2": s2,
            "y2": c["corr2"],
            "tok2": c["tok2"],
            "lat2": c["lat_seq2"],
            "ub2": ub2,
            "can2": c["has4"],
            "s4": s4,
            "y4": c["corr4"],
            "tok4": c["tok4"],
            "lat4": c["lat_seq4"],
            "ub4": ub4,
            "can3": c["has6"],
            "s6": s6,
            "y6": c["corr6"],
            "tok6": c["tok6"],
            "lat6": c["lat_seq6"],
            "ub6": ub6,
            "has8": c["has8"],
            "s8": s8,
            "y8": c["corr8"],
            "tok8": c["tok8"],
            "lat8": c["lat_seq8_from6"],
            "pool_arrs": [(can1, s2), (c["has4"], s4), (c["has6"], s6), (c["has8"], s8)],
        }

    raise ValueError(f"Unknown strategy spec: {spec}")


def _eval_policy_batch(
    pt: dict[str, Any],
    d_i: int,
    pos: np.ndarray | slice,
    taus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a vector of thresholds taus (T,) simultaneously on slice (N,) -> shape (T, N)."""
    t_col = taus[:, None]
    mode = pt["mode"]

    if mode == "static":
        has = pt["has"][d_i, pos][None, :]
        corr = pt["corr"][d_i, pos][None, :]
        conf = pt["conf"][d_i, pos][None, :]
        tok = np.broadcast_to(pt["tok"][d_i, pos][None, :], (len(taus), has.shape[1]))
        lat = np.broadcast_to(pt["lat"][d_i, pos][None, :], (len(taus), has.shape[1]))
        k_end = np.broadcast_to(pt["k_end"][d_i, pos][None, :], (len(taus), has.shape[1]))
        acc = has & (conf >= t_col)
        return acc, acc & corr, tok, lat, np.zeros_like(acc), k_end

    if mode == "seq248":
        can1 = pt["can1"][d_i, pos][None, :]
        s2 = pt["s2"][d_i, pos][None, :]
        y2 = pt["y2"][d_i, pos][None, :]
        tok2 = pt["tok2"][d_i, pos][None, :]
        lat2 = pt["lat2"][d_i, pos][None, :]
        ub2 = pt["ub2"][d_i, pos][None, :]
        can2 = pt["can2"][d_i, pos][None, :]
        s4 = pt["s4"][d_i, pos][None, :]
        y4 = pt["y4"][d_i, pos][None, :]
        tok4 = pt["tok4"][d_i, pos][None, :]
        lat4 = pt["lat4"][d_i, pos][None, :]
        ub4 = pt["ub4"][d_i, pos][None, :]
        has8 = pt["has8"][d_i, pos][None, :]
        s8 = pt["s8"][d_i, pos][None, :]
        y8 = pt["y8"][d_i, pos][None, :]
        tok8 = pt["tok8"][d_i, pos][None, :]
        lat8 = pt["lat8"][d_i, pos][None, :]

        acc1 = can1 & (s2 >= t_col)
        prune2 = (~acc1) & (ub2 < t_col)
        in4 = (~acc1) & (~prune2)
        acc2 = in4 & can2 & (s4 >= t_col)
        prune4 = in4 & (~acc2) & (ub4 < t_col)
        in8 = in4 & (~acc2) & (~prune4)
        acc3 = in8 & has8 & (s8 >= t_col)

        acc = acc1 | acc2 | acc3
        corr = (acc1 & y2) | (acc2 & y4) | (acc3 & y8)
        stop2 = acc1 | prune2
        stop4 = acc2 | prune4
        tok = np.where(stop2, tok2, np.where(stop4, tok4, tok8))
        lat = np.where(stop2, lat2, np.where(stop4, lat4, lat8))
        k_end = np.where(stop2, 2.0, np.where(stop4, 4.0, 8.0))
        pruned = prune2 | prune4
        return acc, corr, tok, lat, pruned, k_end

    # seq2468
    can1 = pt["can1"][d_i, pos][None, :]
    s2 = pt["s2"][d_i, pos][None, :]
    y2 = pt["y2"][d_i, pos][None, :]
    tok2 = pt["tok2"][d_i, pos][None, :]
    lat2 = pt["lat2"][d_i, pos][None, :]
    ub2 = pt["ub2"][d_i, pos][None, :]
    can2 = pt["can2"][d_i, pos][None, :]
    s4 = pt["s4"][d_i, pos][None, :]
    y4 = pt["y4"][d_i, pos][None, :]
    tok4 = pt["tok4"][d_i, pos][None, :]
    lat4 = pt["lat4"][d_i, pos][None, :]
    ub4 = pt["ub4"][d_i, pos][None, :]
    can3 = pt["can3"][d_i, pos][None, :]
    s6 = pt["s6"][d_i, pos][None, :]
    y6 = pt["y6"][d_i, pos][None, :]
    tok6 = pt["tok6"][d_i, pos][None, :]
    lat6 = pt["lat6"][d_i, pos][None, :]
    ub6 = pt["ub6"][d_i, pos][None, :]
    has8 = pt["has8"][d_i, pos][None, :]
    s8 = pt["s8"][d_i, pos][None, :]
    y8 = pt["y8"][d_i, pos][None, :]
    tok8 = pt["tok8"][d_i, pos][None, :]
    lat8 = pt["lat8"][d_i, pos][None, :]

    acc1 = can1 & (s2 >= t_col)
    prune2 = (~acc1) & (ub2 < t_col)
    in4 = (~acc1) & (~prune2)
    acc2 = in4 & can2 & (s4 >= t_col)
    prune4 = in4 & (~acc2) & (ub4 < t_col)
    in6 = in4 & (~acc2) & (~prune4)
    acc3 = in6 & can3 & (s6 >= t_col)
    prune6 = in6 & (~acc3) & (ub6 < t_col)
    in8 = in6 & (~acc3) & (~prune6)
    acc4 = in8 & has8 & (s8 >= t_col)

    acc = acc1 | acc2 | acc3 | acc4
    corr = (acc1 & y2) | (acc2 & y4) | (acc3 & y6) | (acc4 & y8)
    stop2 = acc1 | prune2
    stop4 = acc2 | prune4
    stop6 = acc3 | prune6
    tok = np.where(stop2, tok2, np.where(stop4, tok4, np.where(stop6, tok6, tok8)))
    lat = np.where(stop2, lat2, np.where(stop4, lat4, np.where(stop6, lat6, lat8)))
    k_end = np.where(stop2, 2.0, np.where(stop4, 4.0, np.where(stop6, 6.0, 8.0)))
    pruned = prune2 | prune4 | prune6
    return acc, corr, tok, lat, pruned, k_end


def _data_independent_fixed_grid(u_max: float = 1.0, n_points: int = MAX_GRID_POINTS) -> np.ndarray:
    """Deterministic data-independent LTT threshold grid on [0.05*U_max, 0.995*U_max].

    Because U_max = K_max / (K_max + m) is known a priori solely from the policy
    definition (independent of any calibration or evaluation data), Bonferroni FWER
    control over this fixed hypothesis set is strictly finite-sample valid.
    """
    ub = max(1e-6, float(u_max))
    n_pts = max(1, int(n_points))
    return np.round(np.linspace(0.05 * ub, 0.995 * ub, n_pts), 6)


def _candidate_thresholds(pt: dict[str, Any], d_i: int, pos: np.ndarray | slice) -> np.ndarray:
    """Return strictly data-independent fixed LTT grid scaled only by known policy upper bound."""
    _ = (d_i, pos)
    return _data_independent_fixed_grid(float(pt.get("score_upper_bound", 1.0)), MAX_GRID_POINTS)


def _calibrate_all_alphas_once(
    pt: dict[str, Any],
    d_i: int,
    pos: np.ndarray | slice,
    alphas: tuple[float, ...],
) -> dict[float, float]:
    """Calibrate LTT threshold once across all target risks using strictly data-independent fixed grid."""
    cands = _candidate_thresholds(pt, d_i, pos)
    if len(cands) == 0:
        return {a: 1.01 for a in alphas}
    alpha_per_test = round(max(1e-6, LTT_DELTA / len(cands)), 12)
    acc_mat, corr_mat, _, _, _, _ = _eval_policy_batch(pt, d_i, pos, cands)
    n_acc_vec = np.sum(acc_mat, axis=1)
    n_err_vec = np.sum(acc_mat & (~corr_mat), axis=1)
    ucb_vec = np.asarray(
        [
            _clopper_pearson_upper_cached(int(ne), int(na), alpha_per_test) if na > 0 else 1.0
            for ne, na in zip(n_err_vec, n_acc_vec)
        ],
        dtype=np.float64,
    )
    out: dict[float, float] = {}
    for alpha in alphas:
        valid = np.flatnonzero((n_acc_vec > 0) & (ucb_vec <= alpha))
        if len(valid) == 0:
            out[alpha] = 1.01
        else:
            best_idx = int(valid[np.argmax(n_acc_vec[valid])])
            out[alpha] = float(cands[best_idx])
    return out


# ---------------------------------------------------------------------------
# Upper Concave Hull & Exact Iso-Cost Paired Frontier Comparison
# ---------------------------------------------------------------------------


def _monotone_upper_concave_hull(
    points: list[tuple[str, float, float]],
    *,
    include_zero_abstain: bool = True,
) -> list[tuple[str, float, float]]:
    """Build monotone non-decreasing upper concave envelope over (name, cost, coverage) points.

    With x1 < x2 < x3, concavity requires slope(P1->P2) > slope(P1->P3), i.e.,
    cross = (x2 - x1)*(y3 - y1) - (y2 - y1)*(x3 - x1) < 0. Hence interior point P2 is
    dominated (lies on or below the chord P1-P3) and popped whenever cross >= -1e-12.
    Optionally includes the always-feasible zero-cost abstention vertex ("ABSTAIN_0", 0.0, 0.0).
    """
    pts_in = list(points)
    if include_zero_abstain and not any(abs(c) < 1e-9 and abs(v) < 1e-9 for _, c, v in pts_in):
        pts_in.append(("ABSTAIN_0", 0.0, 0.0))
    pts = sorted(pts_in, key=lambda x: (x[1], -x[2]))
    # Enforce monotone non-decreasing value along increasing cost first (free disposal)
    mono: list[tuple[str, float, float]] = []
    best_v = -1.0
    for nm, c_val, v_val in pts:
        if mono and abs(c_val - mono[-1][1]) < 1e-9:
            # Already sorted by descending value for equal cost; keep highest value only
            continue
        if v_val > best_v + 1e-12 or not mono:
            mono.append((nm, c_val, v_val))
            best_v = max(best_v, v_val)
    hull: list[tuple[str, float, float]] = []
    for p in mono:
        while len(hull) >= 2:
            _, x1, y1 = hull[-2]
            _, x2, y2 = hull[-1]
            _, x3, y3 = p
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross >= -1e-12:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def _interpolate_isocost_ref(
    target_tok: float,
    hull: list[tuple[str, float, float]],
) -> tuple[str, str, float, float]:
    """Locate bracketing hull vertices (k_lo, k_hi), weight w in [0,1], and hull interpolated cov."""
    if len(hull) == 1 or target_tok <= hull[0][1] + 1e-9:
        return hull[0][0], hull[0][0], 0.0, hull[0][2]
    for i in range(len(hull) - 1):
        nm1, x1, y1 = hull[i]
        nm2, x2, y2 = hull[i + 1]
        if target_tok <= x2 + 1e-9:
            w = 0.0 if abs(x2 - x1) < 1e-9 else max(0.0, min(1.0, (target_tok - x1) / (x2 - x1)))
            return nm1, nm2, w, (1.0 - w) * y1 + w * y2
    return hull[-1][0], hull[-1][0], 0.0, hull[-1][2]


def _matched_cov_tok_diff(
    target_cov: float,
    hull: list[tuple[str, float, float]],
    *,
    target_tok: float | None = None,
) -> dict[str, Any]:
    """Compare token budget vs convexified upper concave frontier achieving target_cov."""
    max_cov = hull[-1][2]
    if target_cov > max_cov + 1e-12:
        return {"reachable": False, "exceeds_max_hull_cov": True, "risc_tok_at_cov": None, "tok_saving_frac": None}
    if target_cov < hull[0][2] - 1e-12:
        return {"reachable": False, "exceeds_max_hull_cov": False, "risc_tok_at_cov": None, "tok_saving_frac": None}
    if abs(target_cov - hull[0][2]) <= 1e-9:
        req_tok = hull[0][1]
    else:
        req_tok = None
        for i in range(len(hull) - 1):
            _, x1, y1 = hull[i]
            _, x2, y2 = hull[i + 1]
            if y1 - 1e-9 <= target_cov <= y2 + 1e-9:
                if abs(y2 - y1) < 1e-12:
                    req_tok = x1
                else:
                    frac = max(0.0, min(1.0, (target_cov - y1) / (y2 - y1)))
                    req_tok = x1 + frac * (x2 - x1)
                break
    if req_tok is None:
        return {"reachable": False, "exceeds_max_hull_cov": False, "risc_tok_at_cov": None, "tok_saving_frac": None}
    save_frac = None
    if target_tok is not None and req_tok > 1e-9:
        save_frac = round((float(req_tok) - float(target_tok)) / float(req_tok), 4)
    return {
        "reachable": True,
        "exceeds_max_hull_cov": False,
        "risc_tok_at_cov": round(float(req_tok), 1),
        "tok_saving_frac": save_frac,
    }


# ---------------------------------------------------------------------------
# Main P0 Evaluation Engine
# ---------------------------------------------------------------------------


def _run_p0_dataset(
    ds_name: str,
    c: dict[str, Any],
    specs: list[dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
    alphas: tuple[float, ...] = RISK_ALPHAS_P0,
    abl_alphas: tuple[float, ...] = RISK_ALPHAS_ABL,
) -> dict[str, Any]:
    """Run LTT 50/50 calibration, iso-cost frontier, exactness audit, and ablation summary on one dataset."""
    n_prob = len(c["pids"])
    all_gids = c["gids"]
    cal_gids, eval_gids = _split_group_ids_50_50(all_gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(all_gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(all_gids) if g not in cal_set], dtype=np.int64)

    eval_gids_u, eval_g2c, w_eval_g = _group_bootstrap_weights_from_gids(
        [all_gids[i] for i in eval_pos], n_boot=n_boot, seed=seed
    )
    eval_item_w = w_eval_g[:, np.asarray([eval_g2c[all_gids[i]] for i in eval_pos], dtype=np.int64)].astype(np.float64)
    eval_tot_w = np.maximum(1.0, np.sum(eval_item_w, axis=1).astype(np.float64))

    tensors = {sp["name"]: _prepare_strategy_tensors(sp, c) for sp in specs}
    strat_names = [sp["name"] for sp in specs]

    # Store per-(alpha, strat) summary arrays across permutations and bootstraps
    obs_store: dict[float, dict[str, dict[str, float]]] = {a: {} for a in alphas}
    boot_cov: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
    boot_tok: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
    h201_full_thrs: dict[str, dict[float, list[float]]] = {sn: {a: [] for a in alphas} for sn in strat_names}

    # Pre-allocate accumulators per alpha & strategy
    acc_masks: dict[str, dict[float, list[np.ndarray]]] = {}
    corr_masks: dict[str, dict[float, list[np.ndarray]]] = {}
    audit_strats = {"CertPACT_248_m1.0", "CertPACT_Tri248_m1.0", "CertPACT_Tri248Strict_m1.0"}

    for sn in strat_names:
        pt = tensors[sn]
        thrs_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        cov_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        risk_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        ctrl_by_a: dict[float, list[bool]] = {a: [] for a in alphas}
        tok_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        lat_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        prune_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        kend_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        bcov_by_a = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
        btok_by_a = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
        if sn in audit_strats:
            acc_masks[sn] = {a: [] for a in alphas}
            corr_masks[sn] = {a: [] for a in alphas}

        for d_i in range(n_perms):
            thr_map = _calibrate_all_alphas_once(pt, d_i, cal_pos, alphas)
            if ds_name == "Hard-201":
                full_thr_map = _calibrate_all_alphas_once(pt, d_i, slice(None), alphas)
                for alpha in alphas:
                    h201_full_thrs[sn][alpha].append(full_thr_map[alpha])

            taus_vec = np.asarray([thr_map[a] for a in alphas], dtype=np.float64)
            ev_acc, ev_corr, ev_tok, ev_lat, ev_pru, ev_kend = _eval_policy_batch(pt, d_i, eval_pos, taus_vec)

            n_eval = max(1, len(eval_pos))
            n_acc_a = np.sum(ev_acc, axis=1).astype(np.float64)
            n_err_a = np.sum(ev_acc & (~ev_corr), axis=1).astype(np.float64)
            cov_a = n_acc_a / n_eval
            risk_a = np.where(n_acc_a > 0, n_err_a / np.maximum(1.0, n_acc_a), 0.0)
            tok_mean_a = np.mean(ev_tok, axis=1)
            pru_mean_a = np.mean(ev_pru, axis=1)
            kend_mean_a = np.mean(ev_kend, axis=1)
            lat_mean_a = np.mean(ev_lat, axis=1) if c["has_lat"] else np.full(len(alphas), np.nan)

            # Single BLAS matrix multiply across all alphas for bootstrap!
            bcov_mat = (eval_item_w @ ev_acc.astype(np.float64).T) / eval_tot_w[:, None]
            btok_mat = (eval_item_w @ ev_tok.T) / eval_tot_w[:, None]

            for ai, alpha in enumerate(alphas):
                thrs_by_a[alpha].append(thr_map[alpha])
                cov_by_a[alpha].append(float(cov_a[ai]))
                risk_by_a[alpha].append(float(risk_a[ai]))
                ctrl_by_a[alpha].append(bool(risk_a[ai] <= alpha + 1e-12))
                tok_by_a[alpha].append(float(tok_mean_a[ai]))
                lat_by_a[alpha].append(float(lat_mean_a[ai]))
                prune_by_a[alpha].append(float(pru_mean_a[ai]))
                kend_by_a[alpha].append(float(kend_mean_a[ai]))
                bcov_by_a[alpha] += bcov_mat[:, ai]
                btok_by_a[alpha] += btok_mat[:, ai]
                if sn in audit_strats:
                    acc_masks[sn][alpha].append(ev_acc[ai].copy())
                    corr_masks[sn][alpha].append(ev_corr[ai].copy())

        inv_p = 1.0 / float(n_perms)
        for alpha in alphas:
            obs_store[alpha][sn] = {
                "mean_threshold": round(float(np.mean(thrs_by_a[alpha])), 4),
                "mean_coverage": round(float(np.mean(cov_by_a[alpha])), 5),
                "mean_emp_risk": round(float(np.mean(risk_by_a[alpha])), 5),
                "risk_control_rate": round(float(np.mean(ctrl_by_a[alpha])), 4),
                "avg_tok": round(float(np.mean(tok_by_a[alpha])), 1),
                "avg_e2e_lat_s": None if not c["has_lat"] else round(float(np.mean(lat_by_a[alpha])), 2),
                "prune_rate": round(float(np.mean(prune_by_a[alpha])), 4),
                "avg_k_used": round(float(np.mean(kend_by_a[alpha])), 3),
            }
            boot_cov[alpha][sn] = bcov_by_a[alpha] * inv_p
            boot_tok[alpha][sn] = btok_by_a[alpha] * inv_p

    # Exact algebraic futility pruning audit (cluster vs unpruned, strict vs unpruned)
    pruning_audit: dict[str, Any] = {}
    for cmp_name in ("CertPACT_Tri248_m1.0", "CertPACT_Tri248Strict_m1.0"):
        n_total_eval = n_perms * len(alphas) * len(eval_pos)
        acc_diff = 0
        corr_diff = 0
        tok_savings = []
        prune_rates = []
        for alpha in alphas:
            for d_i in range(n_perms):
                a_ref = acc_masks["CertPACT_248_m1.0"][alpha][d_i]
                a_new = acc_masks[cmp_name][alpha][d_i]
                c_ref = corr_masks["CertPACT_248_m1.0"][alpha][d_i]
                c_new = corr_masks[cmp_name][alpha][d_i]
                acc_diff += int(np.sum(a_ref != a_new))
                corr_diff += int(np.sum(c_ref != c_new))
            tok_savings.append(obs_store[alpha][cmp_name]["avg_tok"] - obs_store[alpha]["CertPACT_248_m1.0"]["avg_tok"])
            prune_rates.append(obs_store[alpha][cmp_name]["prune_rate"])
        pruning_audit[cmp_name] = {
            "acc_mask_mismatch_count": acc_diff,
            "corr_mask_mismatch_count": corr_diff,
            "violation_rate": round(acc_diff / max(1, n_total_eval), 6),
            "mean_prune_rate": round(float(np.mean(prune_rates)), 4),
            "mean_delta_tok_vs_unpruned": round(float(np.mean(tok_savings)), 1),
        }

    # P0-1 Iso-cost frontier analysis against RISC_Add and RISC_TPCS convex hulls
    focus_strats = [
        "Decoupled_PACT_m0.0",
        "Decoupled_PACT_m0.5",
        "Decoupled_PACT_m1.0",
        "CertPACT_248_m0.0",
        "CertPACT_248_m0.5",
        "CertPACT_248_m1.0",
        "CertPACT_248_m2.0",
        "CertPACT_Tri248_m0.5",
        "CertPACT_Tri248_m1.0",
        "CertPACT_Tri248_m2.0",
        "CertPACT_Tri248Strict_m1.0",
        "CertPACT_Tri2468_m0.5",
        "CertPACT_Tri2468_m1.0",
        "CertRISCAdd_248_m0.0",
        "CertRISCAdd_248_m1.0",
    ]
    by_alpha_out: dict[str, Any] = {}
    for alpha in alphas:
        ak = f"{alpha:.2f}"
        st_map = obs_store[alpha]
        add_pts = [(f"RISC_Add_K{k}", st_map[f"RISC_Add_K{k}"]["avg_tok"], st_map[f"RISC_Add_K{k}"]["mean_coverage"]) for k in K_LEVELS]
        tpcs_pts = [(f"RISC_TPCS_K{k}", st_map[f"RISC_TPCS_K{k}"]["avg_tok"], st_map[f"RISC_TPCS_K{k}"]["mean_coverage"]) for k in K_LEVELS]
        add_hull = _monotone_upper_concave_hull(add_pts)
        tpcs_hull = _monotone_upper_concave_hull(tpcs_pts)

        zero_boot = np.zeros(n_boot, dtype=np.float64)

        def _get_cov_tok_boot(nm: str) -> tuple[float, float, np.ndarray, np.ndarray]:
            if nm == "ABSTAIN_0":
                return 0.0, 0.0, zero_boot, zero_boot
            return st_map[nm]["mean_coverage"], st_map[nm]["avg_tok"], boot_cov[alpha][nm], boot_tok[alpha][nm]

        iso_comparisons: dict[str, Any] = {}
        for fn in focus_strats:
            c_tok = st_map[fn]["avg_tok"]
            c_cov = st_map[fn]["mean_coverage"]

            # 1) vs RISC_Add upper concave hull
            a_lo, a_hi, a_w, _ = _interpolate_isocost_ref(c_tok, add_hull)
            c1, t1, bc1, bt1 = _get_cov_tok_boot(a_lo)
            c2, t2, bc2, bt2 = _get_cov_tok_boot(a_hi)
            ref_a_cov_obs = (1.0 - a_w) * c1 + a_w * c2
            ref_a_tok_obs = (1.0 - a_w) * t1 + a_w * t2
            ref_a_cov_b = (1.0 - a_w) * bc1 + a_w * bc2
            ref_a_tok_b = (1.0 - a_w) * bt1 + a_w * bt2
            mc_add = _matched_cov_tok_diff(c_cov, add_hull, target_tok=c_tok)

            # 2) vs RISC_TPCS upper concave hull
            t_lo, t_hi, t_w, _ = _interpolate_isocost_ref(c_tok, tpcs_hull)
            tc1, _, tbc1, _ = _get_cov_tok_boot(t_lo)
            tc2, _, tbc2, _ = _get_cov_tok_boot(t_hi)
            ref_t_cov_obs = (1.0 - t_w) * tc1 + t_w * tc2
            ref_t_cov_b = (1.0 - t_w) * tbc1 + t_w * tbc2
            mc_tpcs = _matched_cov_tok_diff(c_cov, tpcs_hull, target_tok=c_tok)

            # 3) vs RISC_Add_K4 direct
            vs_add_k4 = _summarize_bootstrap_diff(
                c_cov - st_map["RISC_Add_K4"]["mean_coverage"],
                boot_cov[alpha][fn] - boot_cov[alpha]["RISC_Add_K4"],
                n_boot,
            )

            iso_comparisons[fn] = {
                "vs_risc_add_hull": {
                    "ref_bracket": f"{a_lo}*{1.0 - a_w:.2f}+{a_hi}*{a_w:.2f}",
                    "ref_cov": round(ref_a_cov_obs, 5),
                    "delta_coverage": _summarize_bootstrap_diff(c_cov - ref_a_cov_obs, boot_cov[alpha][fn] - ref_a_cov_b, n_boot),
                    "delta_tokens": _summarize_bootstrap_diff(
                        c_tok - ref_a_tok_obs,
                        boot_tok[alpha][fn] - ref_a_tok_b,
                        n_boot,
                    ),
                    "matched_cov_risc_tok": mc_add["risc_tok_at_cov"],
                    "tok_saving_at_matched_cov": None
                    if mc_add["risc_tok_at_cov"] is None
                    else round((c_tok - float(mc_add["risc_tok_at_cov"])) / max(1.0, float(mc_add["risc_tok_at_cov"])), 4),
                    "tok_saving_frac": mc_add["tok_saving_frac"],
                    "exceeds_max_hull_cov": mc_add["exceeds_max_hull_cov"],
                },
                "vs_risc_tpcs_hull": {
                    "ref_bracket": f"{t_lo}*{1.0 - t_w:.2f}+{t_hi}*{t_w:.2f}",
                    "ref_cov": round(ref_t_cov_obs, 5),
                    "delta_coverage": _summarize_bootstrap_diff(c_cov - ref_t_cov_obs, boot_cov[alpha][fn] - ref_t_cov_b, n_boot),
                    "matched_cov_risc_tok": mc_tpcs["risc_tok_at_cov"],
                    "tok_saving_frac": mc_tpcs["tok_saving_frac"],
                    "exceeds_max_hull_cov": mc_tpcs["exceeds_max_hull_cov"],
                },
                "vs_risc_add_k4": {
                    "delta_coverage": vs_add_k4,
                    "delta_tokens": round(c_tok - st_map["RISC_Add_K4"]["avg_tok"], 1),
                },
            }

        # P0-3 Formal 2x2 / 2x3 DiD & pruning paired tests on ABL alphas
        abl_tests: dict[str, Any] = {}
        if alpha in abl_alphas:
            for m_tag in ("0.5", "1.0"):
                did_obs = (
                    (st_map[f"CertPACT_248_m{m_tag}"]["mean_coverage"] - st_map["CertPACT_248_m0.0"]["mean_coverage"])
                    - (st_map[f"Decoupled_PACT_m{m_tag}"]["mean_coverage"] - st_map["Decoupled_PACT_m0.0"]["mean_coverage"])
                )
                did_boot = (
                    (boot_cov[alpha][f"CertPACT_248_m{m_tag}"] - boot_cov[alpha]["CertPACT_248_m0.0"])
                    - (boot_cov[alpha][f"Decoupled_PACT_m{m_tag}"] - boot_cov[alpha]["Decoupled_PACT_m0.0"])
                )
                pru_tok_obs = st_map[f"CertPACT_Tri248_m{m_tag}"]["avg_tok"] - st_map[f"CertPACT_248_m{m_tag}"]["avg_tok"]
                pru_tok_b = boot_tok[alpha][f"CertPACT_Tri248_m{m_tag}"] - boot_tok[alpha][f"CertPACT_248_m{m_tag}"]
                pru_cov_obs = st_map[f"CertPACT_Tri248_m{m_tag}"]["mean_coverage"] - st_map[f"CertPACT_248_m{m_tag}"]["mean_coverage"]
                pru_cov_b = boot_cov[alpha][f"CertPACT_Tri248_m{m_tag}"] - boot_cov[alpha][f"CertPACT_248_m{m_tag}"]
                abl_tests[f"m{m_tag}"] = {
                    "did_coupled_vs_decoupled_cov": _summarize_bootstrap_diff(did_obs, did_boot, n_boot),
                    "pruning_tok_diff": _summarize_bootstrap_diff(pru_tok_obs, pru_tok_b, n_boot),
                    "pruning_cov_diff": _summarize_bootstrap_diff(pru_cov_obs, pru_cov_b, n_boot),
                }

        by_alpha_out[ak] = {
            "strategies": st_map,
            "risc_add_hull": [{"name": nm, "avg_tok": round(tx, 1), "cov": round(cv, 5)} for nm, tx, cv in add_hull],
            "risc_tpcs_hull": [{"name": nm, "avg_tok": round(tx, 1), "cov": round(cv, 5)} for nm, tx, cv in tpcs_hull],
            "iso_comparisons": iso_comparisons,
            "ablation_did_tests": abl_tests,
        }

    return {
        "n_problems": n_prob,
        "n_cal_groups": len(cal_gids),
        "n_eval_groups": len(eval_gids_u),
        "has_lat": c["has_lat"],
        "pruning_exactness_audit": pruning_audit,
        "by_alpha": by_alpha_out,
        "_h201_full_thrs": h201_full_thrs if ds_name == "Hard-201" else {},
    }


def _select_and_lock_p0(
    h201_res: dict[str, Any],
    h201_full_thrs: dict[str, dict[float, list[float]]],
    caches: dict[str, dict[str, Any]],
    specs: list[dict[str, Any]],
    *,
    n_perms: int,
) -> dict[str, Any]:
    """Select unique PACT configuration strictly on Hard-201 and compute zero-tuning external transfer."""
    candidates = ("CertPACT_Tri248_m0.5", "CertPACT_Tri248_m1.0", "CertPACT_Tri2468_m0.5", "CertPACT_Tri2468_m1.0")
    h201_scorecard: dict[str, Any] = {}
    for cn in candidates:
        iso_add_list, iso_tpcs_list, ctrl_list, tok_list, cov_list = [], [], [], [], []
        for a in RISK_ALPHAS_SEL:
            ak = f"{a:.2f}"
            blk = h201_res["by_alpha"][ak]
            st = blk["strategies"][cn]
            ic = blk["iso_comparisons"][cn]
            iso_add_list.append(ic["vs_risc_add_hull"]["delta_coverage"]["diff_B_minus_A"])
            iso_tpcs_list.append(ic["vs_risc_tpcs_hull"]["delta_coverage"]["diff_B_minus_A"])
            ctrl_list.append(st["risk_control_rate"])
            tok_list.append(st["avg_tok"])
            cov_list.append(st["mean_coverage"])
        h201_scorecard[cn] = {
            "min_ctrl_rate_sel": round(min(ctrl_list), 4),
            "mean_cov_sel": round(float(np.mean(cov_list)), 5),
            "mean_tok_sel": round(float(np.mean(tok_list)), 1),
            "mean_delta_iso_add": round(float(np.mean(iso_add_list)), 5),
            "mean_delta_iso_tpcs": round(float(np.mean(iso_tpcs_list)), 5),
            "passes_ctrl_gate": min(ctrl_list) >= 0.98,
        }

    # Strictly select on Hard-201: passing ctrl >= 0.98 and max mean_delta_iso_add
    # Break near-ties (< 0.5pp) in favor of simpler 3-tier Tri248 and lower cost
    eligible = [cn for cn in candidates if h201_scorecard[cn]["passes_ctrl_gate"]]
    if not eligible:
        eligible = list(candidates)
    best_iso = max(h201_scorecard[cn]["mean_delta_iso_add"] for cn in eligible)
    near_best = [cn for cn in eligible if h201_scorecard[cn]["mean_delta_iso_add"] >= best_iso - 0.005]
    locked_name = min(near_best, key=lambda cn: (0 if "Tri248_" in cn else 1, h201_scorecard[cn]["mean_tok_sel"]))
    locked_spec = next(sp for sp in specs if sp["name"] == locked_name)

    # Compute Hard-201 zero-tuning transfer thresholds (mean & q75 conservative across 100 perms)
    compare_transfer = tuple(
        dict.fromkeys([locked_name, "CertPACT_Tri248_m0.5", "CertPACT_Tri248_m1.0", "CertPACT_248_m1.0", "RISC_Add_K4", "RISC_TPCS_K4"])
    )
    spec_by_name = {sp["name"]: sp for sp in specs}

    locked_thresholds: dict[str, Any] = {}
    for alpha in RISK_ALPHAS_P0:
        thrs = h201_full_thrs[locked_name][alpha]
        locked_thresholds[f"{alpha:.2f}"] = {
            "mean_tau": round(float(np.mean(thrs)), 4),
            "q75_tau": round(float(np.quantile(thrs, 0.75)), 4),
            "min_tau": round(float(min(thrs)), 4),
            "max_tau": round(float(max(thrs)), 4),
        }

    transfer_eval: dict[str, Any] = {}
    for ds_name in EXTERNAL_7_DATASETS:
        c = caches[ds_name]
        ds_t: dict[str, Any] = {}
        for alpha in (0.05, 0.08, 0.10, 0.15):
            ak = f"{alpha:.2f}"
            row_m: dict[str, Any] = {}
            for sn in compare_transfer:
                pt = _prepare_strategy_tensors(spec_by_name[sn], c)
                thrs = h201_full_thrs[sn][alpha]
                covs, risks, ctrls, toks = [], [], [], []
                for d_i in range(n_perms):
                    acc, corr, tok, _, _, _ = _eval_policy_batch(pt, d_i, slice(None), np.asarray([thrs[d_i]], dtype=np.float64))
                    na = float(np.sum(acc[0]))
                    ne = float(np.sum(acc[0] & (~corr[0])))
                    r_d = (ne / na) if na > 0 else 0.0
                    covs.append(na / len(c["pids"]))
                    risks.append(r_d)
                    ctrls.append(r_d <= alpha + 1e-12)
                    toks.append(float(np.mean(tok[0])))
                row_m[sn] = {
                    "h201_mean_tau": round(float(np.mean(thrs)), 4),
                    "mean_coverage": round(float(np.mean(covs)), 4),
                    "mean_emp_risk": round(float(np.mean(risks)), 5),
                    "risk_control_rate": round(float(np.mean(ctrls)), 4),
                    "avg_tok": round(float(np.mean(toks)), 1),
                }
            ds_t[ak] = row_m
        transfer_eval[ds_name] = ds_t

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    lock_doc = {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head_at_lock": git_head,
        "selection_dataset": "Hard-201 (exclusively; external datasets untouched in selection)",
        "selection_rule": "max mean_delta_iso_add across alpha={0.05,0.08,0.10,0.15} subject to risk_control_rate>=0.98; prefer 3-tier Tri248 and lower token on <0.5pp near-ties",
        "locked_method": {
            "name": locked_name,
            "routing_tiers": "2->4->8" if locked_spec["kind"] == "coupled_248" else "2->4->6->8",
            "bayesian_shrinkage_m": float(locked_spec["m"]),
            "score_formula": "s_k = (k / (k + m)) * TPCS_k = W_1(k) / (k + m)",
            "early_abstain_pruning": "exact_algebraic_futility_pruning: ub_cluster(k) = (W_1(k) + (8 - k)) / (8 + m) < tau -> early abstain at tier k",
            "strict_fallback_bound": "ub_strict(k) = (sum_v_ret(k) + (8 - k)) / (8 + m)",
            "tier1_accept_gate": "agree_t1 & has2 & (s2 >= tau)",
        },
        "locked_ltt_protocol": {
            "cal_eval_split": "SHA-256 question_group_id 50/50 split",
            "ucb_bound": "exact Clopper-Pearson finite-sample upper confidence bound",
            "fwer_delta": LTT_DELTA,
            "max_grid_points": MAX_GRID_POINTS,
            "grid_selection": "exact_float64_order_statistics_scaling_invariant",
            "primary_alpha_endpoints": [0.05, 0.10, 0.15],
        },
        "locked_verifier": {
            "base_model": "Qwen/Qwen2.5-Math-PRM-7B",
            "primary_adapter": "results/wodag_v2_checkpoints/lora_full310_ep1",
            "primary_adapter_sha256": {
                "adapter_model.safetensors": _sha256_file(CKPT_DIR / "adapter_model.safetensors"),
                "adapter_config.json": _sha256_file(CKPT_DIR / "adapter_config.json"),
            },
            "fresh2025_anti_contamination_adapter_sha256": {
                "adapter_model.safetensors": _sha256_file(NO_A25_CKPT_DIR / "adapter_model.safetensors"),
            },
        },
        "locked_hard201_thresholds": locked_thresholds,
        "hard201_candidate_scorecard": h201_scorecard,
    }
    return {"lock_doc": lock_doc, "transfer_eval": transfer_eval}


# ---------------------------------------------------------------------------
# Markdown Rendering
# ---------------------------------------------------------------------------


def _fmt_iso(blk: dict[str, Any], *, ref_key: str) -> str:
    dc = blk[ref_key]["delta_coverage"]
    p_str = dc["p_value_display"]
    sig = "**" if dc["p_value"] < 0.05 else ""
    return f"{sig}{dc['diff_B_minus_A']*100:+.2f}pp{sig} ({p_str})"


def _render_markdown(report: dict[str, Any]) -> str:
    lock = report["preregistration_lock"]
    locked_name = lock["locked_method"]["name"]
    ds_res = report["datasets"]
    lines: list[str] = [
        "# PACT P0 完备验证报告：等成本前沿 × 精确无用剪枝 × 2×2/2×3 正交消融 × 协议冻结锁",
        "",
        f"- **评测口径**：`n_perms={report['n_perms']}` × 簇 Bootstrap `n_boot={report['n_boot']}`（`seed={report['seed']}`）· 8 数据集全量耗时 `{report['elapsed_s']}s`",
        f"- **P0-2 仅基于 Hard-201 冻结胜出策略**：`{locked_name}`（`m={lock['locked_method']['bayesian_shrinkage_m']}`, 路由 `{lock['locked_method']['routing_tiers']}`, LTT $\\delta={LTT_DELTA}$）",
        "",
        "## 0. Hard-201 选型计分卡（P0-2 零泄漏选型）与精确剪枝审计",
        "",
        "| 候选策略（仅看 Hard-201, α∈{0.05,0.08,0.10,0.15}） | MinCtrlRate | MeanCov | MeanTok | ΔIsoCost vs RISC_Add_Hull | ΔIsoCost vs RISC_TPCS_Hull | 锁定结果 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cn, sc in lock["hard201_candidate_scorecard"].items():
        mark = "**LOCKED**" if cn == locked_name else "—"
        lines.append(
            f"| `{cn}` | {sc['min_ctrl_rate_sel']*100:.1f}% | {sc['mean_cov_sel']*100:.2f}% | {sc['mean_tok_sel']:,.0f} "
            f"| {sc['mean_delta_iso_add']*100:+.2f}pp | {sc['mean_delta_iso_tpcs']*100:+.2f}pp | {mark} |"
        )

    lines.extend(
        [
            "",
            "### 精确代数无用剪枝（Exact Futility Pruning）零偏差审计（对比未剪枝 `CertPACT_248_m1.0`）",
            "",
            "| Dataset | `Tri248_m1.0` 剪枝率 / 省Token / Mask失配率 | `Tri248Strict_m1.0` 剪枝率 / 省Token / Strict失配率 |",
            "| :--- | :--- | :--- |",
        ]
    )
    for ds_name in ALL_8_DATASETS:
        pa = ds_res[ds_name]["pruning_exactness_audit"]
        c_p = pa["CertPACT_Tri248_m1.0"]
        s_p = pa["CertPACT_Tri248Strict_m1.0"]
        lines.append(
            f"| {ds_name} | {c_p['mean_prune_rate']*100:.1f}% / {c_p['mean_delta_tok_vs_unpruned']:+,.0f} / {c_p['violation_rate']*100:.4f}% (`n={c_p['acc_mask_mismatch_count']}`) "
            f"| {s_p['mean_prune_rate']*100:.1f}% / {s_p['mean_delta_tok_vs_unpruned']:+,.0f} / **{s_p['violation_rate']*100:.4f}% (`n={s_p['acc_mask_mismatch_count']}`)** |"
        )

    lines.extend(
        [
            "",
            f"## 1. P0-1 等风险 × 等成本前沿：`{locked_name}` vs `RISC` 上凹包络（α=0.05 / 0.10 / 0.15 / 0.20）",
            "",
            f"| Dataset | α | `{locked_name}` Cov (Risk/Ctrl/Tok/Lat) | 剪枝省Tok vs `248` | `RISC_Add` 同预算点 Cov | **ΔIsoCost vs RISC_Add (p)** | `RISC_TPCS` 同预算点 Cov | **ΔIsoCost vs RISC_TPCS (p)** |",
            "| :--- | :---: | :--- | :---: | :--- | :---: | :--- | :---: |",
        ]
    )
    for ds_name in ALL_8_DATASETS:
        for ak in ("0.05", "0.10", "0.15", "0.20"):
            blk = ds_res[ds_name]["by_alpha"][ak]
            st = blk["strategies"][locked_name]
            ic = blk["iso_comparisons"][locked_name]
            unp_name = locked_name.replace("Tri248", "248").replace("Tri2468", "248")
            unp_tok = blk["strategies"][unp_name]["avg_tok"]
            lat_s = "—" if st["avg_e2e_lat_s"] is None else f"{st['avg_e2e_lat_s']:.1f}s"
            lines.append(
                f"| {ds_name} | {ak} | {st['mean_coverage']*100:.1f}% ({st['mean_emp_risk']*100:.1f}%/{st['risk_control_rate']*100:.0f}%/{st['avg_tok']:,.0f}/{lat_s}) "
                f"| {st['avg_tok'] - unp_tok:+,.0f} "
                f"| {ic['vs_risc_add_hull']['ref_cov']*100:.1f}% ({ic['vs_risc_add_hull']['ref_bracket']}) "
                f"| {_fmt_iso(ic, ref_key='vs_risc_add_hull')} "
                f"| {ic['vs_risc_tpcs_hull']['ref_cov']*100:.1f}% ({ic['vs_risc_tpcs_hull']['ref_bracket']}) "
                f"| {_fmt_iso(ic, ref_key='vs_risc_tpcs_hull')} |"
            )

    lines.extend(
        [
            "",
            "## 2. P0-3 正交 2×2 / 2×3 消融矩阵与超加性交互效应 DiD 检验（α=0.10 & α=0.15）",
            "",
            "| Dataset | α | `FixedK4` (m=0 / m=1.0) | `Decoupled` (m=0 / m=1.0) | `Coupled_248` (m=0 / m=1.0) | `Tri248_m1.0` (Cov/Tok) | DiD交互 `(Coupled - Decoupled)` (p) | `CertRISCAdd_m1.0` (Cov/Tok) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ds_name in ALL_8_DATASETS:
        for ak in ("0.10", "0.15"):
            blk = ds_res[ds_name]["by_alpha"][ak]
            s = blk["strategies"]
            did = blk["ablation_did_tests"]["m1.0"]["did_coupled_vs_decoupled_cov"]
            lines.append(
                f"| {ds_name} | {ak} "
                f"| {s['RISC_TPCS_K4']['mean_coverage']*100:.1f}% / {s['RISC_TPCS_K4_m1.0']['mean_coverage']*100:.1f}% "
                f"| {s['Decoupled_PACT_m0.0']['mean_coverage']*100:.1f}% / {s['Decoupled_PACT_m1.0']['mean_coverage']*100:.1f}% "
                f"| {s['CertPACT_248_m0.0']['mean_coverage']*100:.1f}% / {s['CertPACT_248_m1.0']['mean_coverage']*100:.1f}% "
                f"| {s['CertPACT_Tri248_m1.0']['mean_coverage']*100:.1f}% ({s['CertPACT_Tri248_m1.0']['avg_tok']:,.0f}) "
                f"| {did['diff_B_minus_A']*100:+.2f}pp ({did['p_value_display']}) "
                f"| {s['CertRISCAdd_248_m1.0']['mean_coverage']*100:.1f}% ({s['CertRISCAdd_248_m1.0']['avg_tok']:,.0f}) |"
            )

    lines.extend(
        [
            "",
            "## 3. P0-2 零调参迁移：Hard-201 冻结阈值 → 7 外部数据集（α=0.10 & α=0.15）",
            "",
            f"| Target Dataset | α | `{locked_name}` Cov / Risk / Ctrl / Tok (τ_H201) | `RISC_Add_K4` Cov / Risk / Ctrl | `RISC_TPCS_K4` Cov / Risk / Ctrl |",
            "| :--- | :---: | :--- | :--- | :--- |",
        ]
    )
    tr = report["hard201_zero_tuning_transfer"]
    for ds_name in EXTERNAL_7_DATASETS:
        for ak in ("0.10", "0.15"):
            row = tr[ds_name][ak]
            lk, ra, rt = row[locked_name], row["RISC_Add_K4"], row["RISC_TPCS_K4"]
            lines.append(
                f"| {ds_name} | {ak} "
                f"| {lk['mean_coverage']*100:.1f}% / {lk['mean_emp_risk']*100:.2f}% / {lk['risk_control_rate']*100:.0f}% / {lk['avg_tok']:,.0f} (`{lk['h201_mean_tau']:.3f}`) "
                f"| {ra['mean_coverage']*100:.1f}% / {ra['mean_emp_risk']*100:.2f}% / {ra['risk_control_rate']*100:.0f}% "
                f"| {rt['mean_coverage']*100:.1f}% / {rt['mean_emp_risk']*100:.2f}% / {rt['risk_control_rate']*100:.0f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PACT P0 Complete Verification Suite.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite-lock", action="store_true", help="Allow overwriting an existing preregistration lock JSON.")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = _build_strategy_specs()

    print("[p0-frontier] Loading 8 datasets (incl. fresh2025)...", flush=True)
    datasets = _load_all_redteam_datasets()

    print("[p0-frontier] Building K in {2,4,6,8} shared prefix caches...", flush=True)
    caches = {ds_name: _build_p0_prefix_cache(datasets[ds_name], n_perms=args.n_perms, seed=args.seed) for ds_name in ALL_8_DATASETS}
    print(f"[p0-frontier] Prefix caches ready ({time.time() - t0:.1f}s)", flush=True)

    ds_results: dict[str, Any] = {}
    h201_full_thrs: dict[str, dict[float, list[float]]] = {}
    for ds_name in ALL_8_DATASETS:
        res = _run_p0_dataset(ds_name, caches[ds_name], specs, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
        if ds_name == "Hard-201":
            h201_full_thrs = res.pop("_h201_full_thrs")
        else:
            res.pop("_h201_full_thrs", None)
        ds_results[ds_name] = res
        print(f"[p0-frontier] Finished {ds_name} ({time.time() - t0:.1f}s)", flush=True)

    lock_res = _select_and_lock_p0(ds_results["Hard-201"], h201_full_thrs, caches, specs, n_perms=args.n_perms)

    report: dict[str, Any] = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "datasets": ds_results,
        "preregistration_lock": lock_res["lock_doc"],
        "hard201_zero_tuning_transfer": lock_res["transfer_eval"],
    }

    lock_path = OUT_DIR / "preregistration_lock_certified_pact.json"
    if args.overwrite_lock or not lock_path.exists():
        lock_path.write_text(json.dumps(lock_res["lock_doc"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        print(f"[p0-frontier] Existing lock preserved (pass --overwrite-lock to update): {lock_path}", flush=True)
    (OUT_DIR / "pact_p0_frontier_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "PACT_P0_FRONTIER_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[p0-frontier] COMPLETE in {report['elapsed_s']}s -> {OUT_DIR / 'PACT_P0_FRONTIER_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
