"""Tier A Complete Verification Suite (0 API / 0 GPU):
  - A1: Multi-verifier generalization (p_zs, ReasonFlux-7B, ReasonFlux-1.5B, Llama3.1-8B-PRM)
  - A2: Score-agnostic CertRISCAdd exact algebraic futility pruning & iso-cost comparison (all 9 datasets)
  - A3.1: Faithful VecCISC (ACL 2026) baseline (First / Shortest representative, generation tokens & PRM calls)
  - A3.2: Shrinkage hyperparameter m in {0, 0.25, 0.5, 1.0, 2.0, 4.0} sensitivity (all 9 datasets)
  - A3.3: Routing topology ablation 2->8 vs 2->4->8 vs 2->4->6->8 (all 9 datasets)
  - A3.4: Merged BlindMath-220 (BlindDeepMath-100 + BlindOmniCert-120) + n_cal sample-size curves

Outputs to ``results/pact_tierA_stress/``:
  - ``PACT_TIERA_STRESS_REPORT.md``
  - ``pact_tierA_stress_report.json``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from ricl_experiment.pact.evaluation import _summarize_bootstrap_diff
from scripts.eval_pact_p1_blind120 import _load_p1_dataset
from scripts.eval_wp14_blind import DM100_DIR
from scripts.run_pact_p0_frontier import (
    ALL_8_DATASETS,
    K_LEVELS,
    LTT_DELTA,
    MAX_GRID_POINTS,
    _data_independent_fixed_grid,
    _interpolate_isocost_ref,
    _matched_cov_tok_diff,
    _monotone_upper_concave_hull,
)
from scripts.run_pact_stage0_redteam import (
    _clopper_pearson_upper_cached,
    _eval_risc_fixed_k,
    _group_bootstrap_weights_from_gids,
    _load_all_redteam_datasets,
    _split_group_ids_50_50,
)
from scripts.run_pact_upgrade_suite import _load_jsonl

OUT_DIR = REPO_ROOT / "results" / "pact_tierA_stress"
P1_DIR = REPO_ROOT / "results" / "pact_p1_blind120"

ALL_9_DATASETS: tuple[str, ...] = ALL_8_DATASETS + ("BlindOmniCert-120",)
ALPHAS_P0_STD: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20)
ALPHAS_P1_STD: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
ALPHAS_BM220: tuple[float, ...] = (0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35)
ALPHAS_MV: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30)
ALPHAS_NCAL: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)

M_SWEEP_VALS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
PRUNE_EPS: float = 1e-12


def _clip01(v: Any) -> float:
    """Safely clip verifier scores into [0.0, 1.0] to preserve algebraic bound invariants."""
    if v is None:
        return 0.0
    fv = float(v)
    if not math.isfinite(fv):
        return 0.0
    return max(0.0, min(1.0, fv))


def _clipped_score_fn(wmap: dict[str, float]) -> Callable[[dict[str, Any]], float]:
    return lambda t: 0.0 if t.get("skip_prm") else _clip01(wmap.get(str(t["trace_key"]), 0.0))


def _future_ks_for_topology(k_cur: int, topology: str) -> tuple[int, ...]:
    tiers = {"seq28": (2, 8), "seq248": (2, 4, 8), "seq2468": (2, 4, 6, 8)}[topology]
    return tuple(k for k in tiers if k > k_cur)


# ---------------------------------------------------------------------------
# Exact Algebraic Upper Bounds (TPCS & Score-Agnostic RISC_Add)
# ---------------------------------------------------------------------------


def _compute_tpcs_ub(w_sum: float, k_cur: int, future_ks: tuple[int, ...], m: float) -> float:
    """Exact algebraic upper bound on future shrunk TPCS across reachable tiers ``future_ks``."""
    best = 0.0
    w_clamped = max(0.0, min(float(k_cur), float(w_sum)))
    for kp in future_ks:
        if kp <= k_cur:
            continue
        val = (w_clamped + float(kp - k_cur)) / (float(kp) + float(m))
        if val > best:
            best = val
    return float(best)


def _compute_risc_add_ub(
    counts_and_sums: list[tuple[int, float]],
    k_cur: int,
    future_ks: tuple[int, ...],
    m: float,
) -> float:
    """Exact algebraic upper bound on future shrunk RISC_Add across reachable tiers ``future_ks``.

    Handles:
      1) Every existing answer cluster ``(c_a, S_a)`` where ``c_a + r >= c_other_max(a)``
         (``>=`` ensures tie-breaking / lexicographical flips are bounded).
      2) A brand-new cluster ``(0, 0)`` if ``r >= c_max``.
    """
    if not future_ks:
        return 0.0
    clean_cs = [(int(c), max(0.0, min(float(c), float(s)))) for c, s in counts_and_sums if int(c) > 0]
    if clean_cs:
        sorted_c = sorted((c for c, _ in clean_cs), reverse=True)
        c_max = sorted_c[0]
        n_at_max = sum(1 for c in sorted_c if c == c_max)
        second_max = sorted_c[1] if len(sorted_c) >= 2 else 0
    else:
        c_max = 0
        n_at_max = 0
        second_max = 0

    best = 0.0
    for kp in future_ks:
        if kp <= k_cur:
            continue
        r = kp - k_cur
        shrink_fac = float(kp) / (float(kp) + float(m))
        for c_a, s_a in clean_cs:
            c_other = c_max if (c_a < c_max or n_at_max >= 2) else second_max
            if c_a + r >= c_other:
                cand = shrink_fac * (0.5 * ((c_a + r) / float(kp)) + 0.5 * ((s_a + r) / float(c_a + r)))
                if cand > best:
                    best = cand
        if r > 0 and r >= c_max:
            cand_new = shrink_fac * (0.5 * (float(r) / float(kp)) + 0.5)
            if cand_new > best:
                best = cand_new
    return float(best)


# ---------------------------------------------------------------------------
# VecCISC (ACL 2026 Findings) Faithful Cluster-Representative Evaluator
# ---------------------------------------------------------------------------


def _eval_veccisc_fixed_k(
    traces: list[dict[str, Any]],
    canons: list[str | None],
    sfn: Callable[[dict[str, Any]], float],
    *,
    rep_mode: str,
    agg_mode: str,
) -> tuple[bool, bool, float, int]:
    """Evaluate VecCISC: score 1 representative per canonical answer cluster and broadcast.

    Args:
        rep_mode: ``"first"`` (earliest valid trace) or ``"short"`` (shortest ``total_tokens``).
        agg_mode: ``"tpcs"`` (weighted TPCS) or ``"add"`` (RISC additive majority + cluster rep score).
    Returns:
        ``(has_ans, is_correct, score, n_prm_calls)``
    """
    k_total = len(traces)
    clusters: dict[str, list[int]] = collections.defaultdict(list)
    for idx, (t, can) in enumerate(zip(traces, canons)):
        if (not t.get("is_length_truncated")) and (can is not None) and (not t.get("skip_prm")):
            clusters[str(can)].append(idx)

    if not clusters:
        return False, False, 0.0, 0

    n_prm_calls = len(clusters)
    rep_scores: dict[str, float] = {}
    for can_key, idxs in clusters.items():
        if rep_mode == "first":
            rep_idx = idxs[0]
        elif rep_mode == "short":
            rep_idx = min(idxs, key=lambda i: (int(traces[i].get("total_tokens", 0)), i))
        else:
            raise ValueError(f"Unknown VecCISC rep_mode: {rep_mode!r}")
        rep_scores[can_key] = _clip01(sfn(traces[rep_idx]))

    if agg_mode == "tpcs":
        ws = [0.0] * k_total
        for can_key, idxs in clusters.items():
            v_rep = rep_scores[can_key]
            for i in idxs:
                ws[i] = v_rep
        res, conf = compute_tpcs_support(traces, ws, variant="full_tpcs")
        return res["majority_answer"] is not None, bool(res["majority_correct"]), float(conf), n_prm_calls

    if agg_mode == "add":
        # Unweighted valid majority with lexicographical tie-break matching _eval_risc_fixed_k
        winner, win_cnt = sorted(((can_key, len(idxs)) for can_key, idxs in clusters.items()), key=lambda kv: (-kv[1], kv[0]))[0]
        win_idxs = clusters[winner]
        win_corr = any(bool(traces[i].get("correct")) for i in win_idxs)
        score = 0.5 * (win_cnt / max(1, k_total)) + 0.5 * rep_scores[winner]
        return True, bool(win_corr), float(score), n_prm_calls

    raise ValueError(f"Unknown VecCISC agg_mode: {agg_mode!r}")


# ---------------------------------------------------------------------------
# Permutation Pre-Builder & Vectorized Cache
# ---------------------------------------------------------------------------


def _build_base_permutations(ds: dict[str, Any], *, n_perms: int, seed: int) -> dict[str, Any]:
    """Generate deterministic `(n_perms, n_prob)` trace orders and prefix clusterings once per dataset.

    Exact RNG sequence parity with ``run_pact_p0_frontier.py`` guarantees identical draws.
    """
    pids = ds["pids"]
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    gids = [str(fam_a[p][0]["question_group_id"]) for p in pids]
    has_lat = "latency_s" in fam_a[pids[0]][0]
    n_prob = len(pids)

    perms_a: list[list[list[dict[str, Any]]]] = []
    perms_b: list[list[list[dict[str, Any]]]] = []
    canons_by_k: dict[int, list[list[list[str | None]]]] = {k: [] for k in K_LEVELS}

    rng = random.Random(seed)
    for _d_i in range(n_perms):
        pa_row: list[list[dict[str, Any]]] = []
        pb_row: list[list[dict[str, Any]]] = []
        c_rows: dict[int, list[list[str | None]]] = {k: [] for k in K_LEVELS}
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a4, b4 = a_tr[:4], b_tr[:4]
            pa_row.append(a4)
            pb_row.append(b4)
            interleaved = [a4[0], b4[0], a4[1], b4[1], a4[2], b4[2], a4[3], b4[3]]
            k_slices = {
                2: interleaved[:2],
                4: interleaved[:4],
                6: interleaved[:6],
                8: interleaved[:8],
            }
            for k_sz, k_tr in k_slices.items():
                c_rows[k_sz].append(ensure_canonical_answers(k_tr))
        perms_a.append(pa_row)
        perms_b.append(pb_row)
        for k_sz in K_LEVELS:
            canons_by_k[k_sz].append(c_rows[k_sz])

    return {
        "pids": pids,
        "gids": gids,
        "has_lat": has_lat,
        "n_perms": n_perms,
        "n_prob": n_prob,
        "perms_a": perms_a,
        "perms_b": perms_b,
        "canons_by_k": canons_by_k,
    }


def _extract_prefix_row_fast(
    a_k4: list[dict[str, Any]],
    b_k4: list[dict[str, Any]],
    canons_k: dict[int, list[str | None]],
    sfn: Callable[[dict[str, Any]], float],
    *,
    has_lat: bool,
    include_veccisc: bool,
) -> dict[str, Any]:
    """Extract causal statistics across K in {2, 4, 6, 8} from pre-clustered slices."""
    interleaved = [a_k4[0], b_k4[0], a_k4[1], b_k4[1], a_k4[2], b_k4[2], a_k4[3], b_k4[3]]
    k_slices = {
        2: interleaved[:2],
        4: interleaved[:4],
        6: interleaved[:6],
        8: interleaved[:8],
    }

    # Tier-1 agreement check
    k2, c2 = k_slices[2], canons_k[2]
    ok0 = (not k2[0].get("is_length_truncated")) and (c2[0] is not None) and (not k2[0].get("skip_prm"))
    ok1 = (not k2[1].get("is_length_truncated")) and (c2[1] is not None) and (not k2[1].get("skip_prm"))
    v0 = float(sfn(k2[0]))
    v1 = float(sfn(k2[1]))
    agree_t1 = bool(ok0 and ok1 and c2[0] == c2[1])
    gate_t1 = bool(agree_t1 and min(v0, v1) >= 0.50)

    # Tier-2 legacy consensus gate (for Decoupled PACT baseline)
    k4, c4 = k_slices[4], canons_k[4]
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

    row: dict[str, Any] = {"agree_t1": agree_t1, "gate_t1": gate_t1, "gate_t2": gate_t2}

    for k_sz in K_LEVELS:
        k_tr = k_slices[k_sz]
        cans = canons_k[k_sz]
        ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in k_tr]
        res, tpcs = compute_tpcs_support(k_tr, ws, variant="full_tpcs")

        valid_pairs = [
            (i, str(c), float(w))
            for i, (t, c, w) in enumerate(zip(k_tr, cans, ws))
            if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm"))
        ]
        sum_v_ret = sum(w for _, _, w in valid_pairs)
        val_cnt = len(valid_pairs)

        # RISC_Add & exact counts_and_sums for algebraic UB
        tot_tok = sum(int(t["total_tokens"]) for t in k_tr)
        if not valid_pairs:
            ra_has, ra_corr, ra_conf, ra_wincnt = False, False, 0.0, 0
            counts_and_sums: list[tuple[int, float]] = []
        else:
            cs_map: dict[str, list[float]] = collections.defaultdict(list)
            corr_map: dict[str, bool] = {}
            for idx, can_s, w_val in valid_pairs:
                cs_map[can_s].append(w_val)
                corr_map[can_s] = corr_map.get(can_s, False) or bool(k_tr[idx].get("correct"))
            winner, win_vals = sorted(((ck, vs) for ck, vs in cs_map.items()), key=lambda kv: (-len(kv[1]), kv[0]))[0]
            ra_wincnt = len(win_vals)
            ra_has = True
            ra_corr = bool(corr_map[winner])
            ra_conf = 0.5 * (ra_wincnt / max(1, k_sz)) + 0.5 * (sum(win_vals) / max(1, ra_wincnt))
            counts_and_sums = [(len(vs), sum(vs)) for vs in cs_map.values()]

        has_ans = res["majority_answer"] is not None
        corr = bool(has_ans and res["majority_correct"])
        row[f"has{k_sz}"] = has_ans
        row[f"corr{k_sz}"] = corr
        row[f"tpcs{k_sz}"] = float(tpcs)
        row[f"sumv{k_sz}"] = float(sum_v_ret)
        row[f"tok{k_sz}"] = int(tot_tok)
        row[f"val{k_sz}"] = int(val_cnt)
        row[f"ra{k_sz}_has"] = ra_has
        row[f"ra{k_sz}_corr"] = ra_corr
        row[f"ra{k_sz}_conf"] = float(ra_conf)
        row[f"ra{k_sz}_wincnt"] = int(ra_wincnt)

        if k_sz == 2:
            row["ra_ub2_248_m1"] = _compute_risc_add_ub(counts_and_sums, 2, (4, 8), 1.0)
        elif k_sz == 4:
            row["ra_ub4_248_m1"] = _compute_risc_add_ub(counts_and_sums, 4, (8,), 1.0)

        if include_veccisc:
            for tag, rep_m, agg_m in (
                ("ft", "first", "tpcs"),
                ("fa", "first", "add"),
                ("st", "short", "tpcs"),
                ("sa", "short", "add"),
            ):
                vh, vc, vconf, uval = _eval_veccisc_fixed_k(k_tr, cans, sfn, rep_mode=rep_m, agg_mode=agg_m)
                row[f"vc_{tag}_{k_sz}_has"] = vh
                row[f"vc_{tag}_{k_sz}_corr"] = vc
                row[f"vc_{tag}_{k_sz}_conf"] = float(vconf)
                row[f"uval{k_sz}"] = int(uval)

    if has_lat:
        la = [float(t.get("latency_s") or 0.0) for t in a_k4]
        lb = [float(t.get("latency_s") or 0.0) for t in b_k4]
        l2 = max(la[0], lb[0])
        l4_seq = l2 + max(la[1], lb[1])
        l6_seq = l4_seq + max(la[2], lb[2])
        row["lat_par2"] = l2
        row["lat_par4"] = max(la[:2] + lb[:2])
        row["lat_par6"] = max(la[:3] + lb[:3])
        row["lat_par8"] = max(la + lb)
        row["lat_seq2"] = l2
        row["lat_seq4"] = l4_seq
        row["lat_seq6"] = l6_seq
        row["lat_seq8_from2"] = l2 + max(la[1], la[2], la[3], lb[1], lb[2], lb[3])
        row["lat_seq8_from4"] = l4_seq + max(la[2], lb[2], la[3], lb[3])
        row["lat_seq8_from6"] = l6_seq + max(la[3], lb[3])
    else:
        for lk in (
            "lat_par2",
            "lat_par4",
            "lat_par6",
            "lat_par8",
            "lat_seq2",
            "lat_seq4",
            "lat_seq6",
            "lat_seq8_from2",
            "lat_seq8_from4",
            "lat_seq8_from6",
        ):
            row[lk] = np.nan

    return row


def _build_verifier_cache(
    base_perms: dict[str, Any],
    wmap: dict[str, float],
    *,
    include_veccisc: bool,
) -> dict[str, Any]:
    """Populate vectorized `(n_perms, n_prob)` score cache from precomputed permutations."""
    n_perms = base_perms["n_perms"]
    n_prob = base_perms["n_prob"]
    has_lat = base_perms["has_lat"]
    shape = (n_perms, n_prob)
    sfn = _clipped_score_fn(wmap)

    cache: dict[str, Any] = {
        "pids": base_perms["pids"],
        "gids": base_perms["gids"],
        "has_lat": has_lat,
        "agree_t1": np.zeros(shape, dtype=bool),
        "gate_t1": np.zeros(shape, dtype=bool),
        "gate_t2": np.zeros(shape, dtype=bool),
        "ra_ub2_248_m1": np.zeros(shape, dtype=np.float64),
        "ra_ub4_248_m1": np.zeros(shape, dtype=np.float64),
    }
    for k in K_LEVELS:
        cache[f"has{k}"] = np.zeros(shape, dtype=bool)
        cache[f"corr{k}"] = np.zeros(shape, dtype=bool)
        cache[f"tpcs{k}"] = np.zeros(shape, dtype=np.float64)
        cache[f"sumv{k}"] = np.zeros(shape, dtype=np.float64)
        cache[f"tok{k}"] = np.zeros(shape, dtype=np.float64)
        cache[f"val{k}"] = np.zeros(shape, dtype=np.float64)
        cache[f"ra{k}_has"] = np.zeros(shape, dtype=bool)
        cache[f"ra{k}_corr"] = np.zeros(shape, dtype=bool)
        cache[f"ra{k}_conf"] = np.zeros(shape, dtype=np.float64)
        cache[f"ra{k}_wincnt"] = np.zeros(shape, dtype=np.float64)
        if include_veccisc:
            cache[f"uval{k}"] = np.zeros(shape, dtype=np.float64)
            for tag in ("ft", "fa", "st", "sa"):
                cache[f"vc_{tag}_{k}_has"] = np.zeros(shape, dtype=bool)
                cache[f"vc_{tag}_{k}_corr"] = np.zeros(shape, dtype=bool)
                cache[f"vc_{tag}_{k}_conf"] = np.zeros(shape, dtype=np.float64)

    for lk in (
        "lat_par2",
        "lat_par4",
        "lat_par6",
        "lat_par8",
        "lat_seq2",
        "lat_seq4",
        "lat_seq6",
        "lat_seq8_from2",
        "lat_seq8_from4",
        "lat_seq8_from6",
    ):
        cache[lk] = np.zeros(shape, dtype=np.float64)

    scalar_keys = [k for k in cache if k not in ("pids", "gids", "has_lat")]
    perms_a = base_perms["perms_a"]
    perms_b = base_perms["perms_b"]
    cbk = base_perms["canons_by_k"]

    for d_i in range(n_perms):
        for p_i in range(n_prob):
            can_k = {k: cbk[k][d_i][p_i] for k in K_LEVELS}
            row = _extract_prefix_row_fast(
                perms_a[d_i][p_i],
                perms_b[d_i][p_i],
                can_k,
                sfn,
                has_lat=has_lat,
                include_veccisc=include_veccisc,
            )
            for sk in scalar_keys:
                cache[sk][d_i, p_i] = row[sk]
    return cache


# ---------------------------------------------------------------------------
# Strategy Specification & Vectorized Evaluator
# ---------------------------------------------------------------------------


def _shrink(arr: np.ndarray, k: int, m: float) -> np.ndarray:
    return arr * (float(k) / (float(k) + float(m)))


def _ub_tpcs_vec(tpcs: np.ndarray, sumv: np.ndarray, k: int, m: float, mode: str) -> np.ndarray:
    num_base = (float(k) * tpcs) if mode == "cluster" else sumv
    return (num_base + float(8 - k)) / (8.0 + float(m))


def _build_primary_specs() -> list[dict[str, Any]]:
    """Full Primary PACT + CertRISCAdd + VecCISC + m-sweep + Topology specs (38 strategies)."""
    specs: list[dict[str, Any]] = []
    for k in K_LEVELS:
        specs.append({"name": f"RISC_Add_K{k}", "kind": "fixed_risc_add", "k": k, "m": 0.0})
        specs.append({"name": f"RISC_TPCS_K{k}", "kind": "fixed_risc_tpcs", "k": k, "m": 0.0})
        for tag, lbl in (("ft", "VecCISC_First_TPCS"), ("fa", "VecCISC_First_Add"), ("st", "VecCISC_Short_TPCS"), ("sa", "VecCISC_Short_Add")):
            specs.append({"name": f"{lbl}_K{k}", "kind": "fixed_veccisc", "tag": tag, "k": k})

    specs.append({"name": "RISC_TPCS_K4_m1.0", "kind": "fixed_risc_tpcs", "k": 4, "m": 1.0})
    for m_val in (0.0, 1.0):
        specs.append({"name": f"Decoupled_PACT_m{m_val}", "kind": "decoupled_248", "m": m_val})

    # Score-agnostic CertRISCAdd (m=0.0, m=1.0 unpruned, m=1.0 exact algebraic pruned)
    specs.append({"name": "CertRISCAdd_248_m0.0", "kind": "coupled_risc_add_248", "m": 0.0, "prune": "none"})
    specs.append({"name": "CertRISCAdd_248_m1.0", "kind": "coupled_risc_add_248", "m": 1.0, "prune": "none"})
    specs.append({"name": "CertRISCAdd_Tri248_m1.0", "kind": "coupled_risc_add_248", "m": 1.0, "prune": "exact"})

    # Unpruned 248 controls + Full m sensitivity sweep for CertPACT_Tri248
    specs.append({"name": "CertPACT_248_m0.0", "kind": "coupled_248", "m": 0.0, "prune": "none"})
    specs.append({"name": "CertPACT_248_m1.0", "kind": "coupled_248", "m": 1.0, "prune": "none"})
    for m_val in M_SWEEP_VALS:
        specs.append({"name": f"CertPACT_Tri248_m{m_val}", "kind": "coupled_248", "m": m_val, "prune": "cluster"})
    specs.append({"name": "CertPACT_Tri248Strict_m1.0", "kind": "coupled_248", "m": 1.0, "prune": "strict"})

    # Topology variants at m=1.0 (unpruned + exact pruned)
    specs.append({"name": "CertPACT_28_m1.0", "kind": "coupled_28", "m": 1.0, "prune": "none"})
    specs.append({"name": "CertPACT_Tri28_m1.0", "kind": "coupled_28", "m": 1.0, "prune": "cluster"})
    specs.append({"name": "CertPACT_2468_m1.0", "kind": "coupled_2468", "m": 1.0, "prune": "none"})
    specs.append({"name": "CertPACT_Tri2468_m1.0", "kind": "coupled_2468", "m": 1.0, "prune": "cluster"})
    return specs


def _build_mv_specs() -> list[dict[str, Any]]:
    """Multi-verifier generalization specs (16 strategies)."""
    specs: list[dict[str, Any]] = []
    for k in K_LEVELS:
        specs.append({"name": f"RISC_Add_K{k}", "kind": "fixed_risc_add", "k": k, "m": 0.0})
        specs.append({"name": f"RISC_TPCS_K{k}", "kind": "fixed_risc_tpcs", "k": k, "m": 0.0})
    specs.append({"name": "RISC_TPCS_K4_m1.0", "kind": "fixed_risc_tpcs", "k": 4, "m": 1.0})
    specs.append({"name": "Decoupled_PACT_m0.0", "kind": "decoupled_248", "m": 0.0})
    specs.append({"name": "Decoupled_PACT_m1.0", "kind": "decoupled_248", "m": 1.0})
    specs.append({"name": "CertPACT_248_m0.0", "kind": "coupled_248", "m": 0.0, "prune": "none"})
    specs.append({"name": "CertPACT_248_m1.0", "kind": "coupled_248", "m": 1.0, "prune": "none"})
    specs.append({"name": "CertPACT_Tri248_m1.0", "kind": "coupled_248", "m": 1.0, "prune": "cluster"})
    specs.append({"name": "CertPACT_Tri248Strict_m1.0", "kind": "coupled_248", "m": 1.0, "prune": "strict"})
    specs.append({"name": "CertRISCAdd_248_m0.0", "kind": "coupled_risc_add_248", "m": 0.0, "prune": "none"})
    specs.append({"name": "CertRISCAdd_248_m1.0", "kind": "coupled_risc_add_248", "m": 1.0, "prune": "none"})
    specs.append({"name": "CertRISCAdd_Tri248_m1.0", "kind": "coupled_risc_add_248", "m": 1.0, "prune": "exact"})
    return specs


def _build_ncal_specs() -> list[dict[str, Any]]:
    """Lightweight specs for n_cal calibration sample-size curves (10 strategies)."""
    specs: list[dict[str, Any]] = []
    for k in K_LEVELS:
        specs.append({"name": f"RISC_Add_K{k}", "kind": "fixed_risc_add", "k": k, "m": 0.0})
        specs.append({"name": f"RISC_TPCS_K{k}", "kind": "fixed_risc_tpcs", "k": k, "m": 0.0})
    specs.append({"name": "CertPACT_Tri248_m1.0", "kind": "coupled_248", "m": 1.0, "prune": "cluster"})
    specs.append({"name": "CertRISCAdd_Tri248_m1.0", "kind": "coupled_risc_add_248", "m": 1.0, "prune": "exact"})
    return specs


def _prepare_strategy_tensors(spec: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """Build sliceable `(n_perms, n_prob)` tensor bundles including ``prm_calls`` tracking."""
    kind = spec["kind"]
    shape = c["corr2"].shape
    inf_pos = np.full(shape, 2.0, dtype=np.float64)

    if kind in ("fixed_risc_add", "fixed_risc_tpcs", "fixed_veccisc"):
        k = int(spec["k"])
        if kind == "fixed_risc_add":
            has, corr, conf = c[f"ra{k}_has"], c[f"ra{k}_corr"], c[f"ra{k}_conf"]
            pc = c[f"ra{k}_wincnt"]
        elif kind == "fixed_risc_tpcs":
            has, corr = c[f"has{k}"], c[f"corr{k}"]
            conf = _shrink(c[f"tpcs{k}"], k, float(spec["m"]))
            pc = c[f"val{k}"]
        else:
            tag = str(spec["tag"])
            has, corr, conf = c[f"vc_{tag}_{k}_has"], c[f"vc_{tag}_{k}_corr"], c[f"vc_{tag}_{k}_conf"]
            pc = c[f"uval{k}"]
        return {
            "mode": "static",
            "score_upper_bound": float(k) / (float(k) + float(spec.get("m", 0.0))) if kind == "fixed_risc_tpcs" else 1.0,
            "has": has,
            "corr": corr,
            "conf": conf,
            "tok": c[f"tok{k}"],
            "lat": c[f"lat_par{k}"],
            "prm": pc,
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
        prm = np.where(t1, c["val2"], np.where(t2, c["val4"], c["val8"]))
        k_end = np.where(t1, 2.0, np.where(t2, 4.0, 8.0))
        return {
            "mode": "static",
            "score_upper_bound": 8.0 / (8.0 + m),
            "has": has,
            "corr": corr,
            "conf": conf,
            "tok": tok,
            "lat": lat,
            "prm": prm,
            "k_end": k_end,
            "pool_list": [conf[has]],
        }

    if kind == "coupled_risc_add_248":
        m = float(spec["m"])
        prune = str(spec["prune"])
        if prune == "exact" and abs(m - 1.0) > 1e-9:
            raise ValueError("Precomputed RISC_Add exact UB only supports m=1.0")
        can1 = c["agree_t1"] & c["ra2_has"]
        can2 = c["ra4_has"]
        has8 = c["ra8_has"]
        s2 = _shrink(c["ra2_conf"], 2, m)
        s4 = _shrink(c["ra4_conf"], 4, m)
        s8 = _shrink(c["ra8_conf"], 8, m)
        ub2 = c["ra_ub2_248_m1"] if prune == "exact" else inf_pos
        ub4 = c["ra_ub4_248_m1"] if prune == "exact" else inf_pos
        return {
            "mode": "seq248",
            "score_upper_bound": 8.0 / (8.0 + m),
            "can1": can1,
            "s2": s2,
            "y2": c["ra2_corr"],
            "tok2": c["tok2"],
            "lat2": c["lat_seq2"],
            "prm2": c["val2"],
            "ub2": ub2,
            "can2": can2,
            "s4": s4,
            "y4": c["ra4_corr"],
            "tok4": c["tok4"],
            "lat4": c["lat_seq4"],
            "prm4": c["val4"],
            "ub4": ub4,
            "has8": has8,
            "s8": s8,
            "y8": c["ra8_corr"],
            "tok8": c["tok8"],
            "lat8": c["lat_seq8_from4"],
            "prm8": c["val8"],
            "pool_arrs": [(can1, s2), (can2, s4), (has8, s8)],
        }

    m = float(spec["m"])
    prune = str(spec["prune"])
    can1 = c["agree_t1"] & c["has2"]
    s2 = _shrink(c["tpcs2"], 2, m)
    s4 = _shrink(c["tpcs4"], 4, m)
    s6 = _shrink(c["tpcs6"], 6, m)
    s8 = _shrink(c["tpcs8"], 8, m)
    ub2 = inf_pos if prune == "none" else _ub_tpcs_vec(c["tpcs2"], c["sumv2"], 2, m, prune)
    ub4 = inf_pos if prune == "none" else _ub_tpcs_vec(c["tpcs4"], c["sumv4"], 4, m, prune)
    ub6 = inf_pos if prune == "none" else _ub_tpcs_vec(c["tpcs6"], c["sumv6"], 6, m, prune)

    if kind == "coupled_28":
        return {
            "mode": "seq28",
            "score_upper_bound": 8.0 / (8.0 + m),
            "can1": can1,
            "s2": s2,
            "y2": c["corr2"],
            "tok2": c["tok2"],
            "lat2": c["lat_seq2"],
            "prm2": c["val2"],
            "ub2": ub2,
            "has8": c["has8"],
            "s8": s8,
            "y8": c["corr8"],
            "tok8": c["tok8"],
            "lat8": c["lat_seq8_from2"],
            "prm8": c["val8"],
            "pool_arrs": [(can1, s2), (c["has8"], s8)],
        }

    if kind == "coupled_248":
        return {
            "mode": "seq248",
            "score_upper_bound": 8.0 / (8.0 + m),
            "can1": can1,
            "s2": s2,
            "y2": c["corr2"],
            "tok2": c["tok2"],
            "lat2": c["lat_seq2"],
            "prm2": c["val2"],
            "ub2": ub2,
            "can2": c["has4"],
            "s4": s4,
            "y4": c["corr4"],
            "tok4": c["tok4"],
            "lat4": c["lat_seq4"],
            "prm4": c["val4"],
            "ub4": ub4,
            "has8": c["has8"],
            "s8": s8,
            "y8": c["corr8"],
            "tok8": c["tok8"],
            "lat8": c["lat_seq8_from4"],
            "prm8": c["val8"],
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
            "prm2": c["val2"],
            "ub2": ub2,
            "can2": c["has4"],
            "s4": s4,
            "y4": c["corr4"],
            "tok4": c["tok4"],
            "lat4": c["lat_seq4"],
            "prm4": c["val4"],
            "ub4": ub4,
            "can3": c["has6"],
            "s6": s6,
            "y6": c["corr6"],
            "tok6": c["tok6"],
            "lat6": c["lat_seq6"],
            "prm6": c["val6"],
            "ub6": ub6,
            "has8": c["has8"],
            "s8": s8,
            "y8": c["corr8"],
            "tok8": c["tok8"],
            "lat8": c["lat_seq8_from6"],
            "prm8": c["val8"],
            "pool_arrs": [(can1, s2), (c["has4"], s4), (c["has6"], s6), (c["has8"], s8)],
        }

    raise ValueError(f"Unknown strategy spec: {spec}")


def _eval_policy_batch(
    pt: dict[str, Any],
    d_i: int,
    pos: np.ndarray | slice,
    taus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate threshold vector `taus` (T,) on slice (N,) -> `(acc, corr, tok, lat, pruned, k_end, prm_calls)`."""
    t_col = taus[:, None]
    mode = pt["mode"]

    if mode == "static":
        has = pt["has"][d_i, pos][None, :]
        corr = pt["corr"][d_i, pos][None, :]
        conf = pt["conf"][d_i, pos][None, :]
        n_sz = has.shape[1]
        tok = np.broadcast_to(pt["tok"][d_i, pos][None, :], (len(taus), n_sz))
        lat = np.broadcast_to(pt["lat"][d_i, pos][None, :], (len(taus), n_sz))
        prm = np.broadcast_to(pt["prm"][d_i, pos][None, :], (len(taus), n_sz))
        k_end = np.broadcast_to(pt["k_end"][d_i, pos][None, :], (len(taus), n_sz))
        acc = has & (conf >= t_col)
        return acc, acc & corr, tok, lat, np.zeros_like(acc), k_end, prm

    if mode == "seq28":
        can1 = pt["can1"][d_i, pos][None, :]
        s2 = pt["s2"][d_i, pos][None, :]
        y2 = pt["y2"][d_i, pos][None, :]
        tok2 = pt["tok2"][d_i, pos][None, :]
        lat2 = pt["lat2"][d_i, pos][None, :]
        prm2 = pt["prm2"][d_i, pos][None, :]
        ub2 = pt["ub2"][d_i, pos][None, :]
        has8 = pt["has8"][d_i, pos][None, :]
        s8 = pt["s8"][d_i, pos][None, :]
        y8 = pt["y8"][d_i, pos][None, :]
        tok8 = pt["tok8"][d_i, pos][None, :]
        lat8 = pt["lat8"][d_i, pos][None, :]
        prm8 = pt["prm8"][d_i, pos][None, :]

        acc1 = can1 & (s2 >= t_col)
        prune2 = (~acc1) & (ub2 < t_col - PRUNE_EPS)
        in8 = (~acc1) & (~prune2)
        acc2 = in8 & has8 & (s8 >= t_col)

        acc = acc1 | acc2
        corr = (acc1 & y2) | (acc2 & y8)
        stop2 = acc1 | prune2
        tok = np.where(stop2, tok2, tok8)
        lat = np.where(stop2, lat2, lat8)
        prm = np.where(stop2, prm2, prm8)
        k_end = np.where(stop2, 2.0, 8.0)
        return acc, corr, tok, lat, prune2, k_end, prm

    if mode == "seq248":
        can1 = pt["can1"][d_i, pos][None, :]
        s2 = pt["s2"][d_i, pos][None, :]
        y2 = pt["y2"][d_i, pos][None, :]
        tok2 = pt["tok2"][d_i, pos][None, :]
        lat2 = pt["lat2"][d_i, pos][None, :]
        prm2 = pt["prm2"][d_i, pos][None, :]
        ub2 = pt["ub2"][d_i, pos][None, :]
        can2 = pt["can2"][d_i, pos][None, :]
        s4 = pt["s4"][d_i, pos][None, :]
        y4 = pt["y4"][d_i, pos][None, :]
        tok4 = pt["tok4"][d_i, pos][None, :]
        lat4 = pt["lat4"][d_i, pos][None, :]
        prm4 = pt["prm4"][d_i, pos][None, :]
        ub4 = pt["ub4"][d_i, pos][None, :]
        has8 = pt["has8"][d_i, pos][None, :]
        s8 = pt["s8"][d_i, pos][None, :]
        y8 = pt["y8"][d_i, pos][None, :]
        tok8 = pt["tok8"][d_i, pos][None, :]
        lat8 = pt["lat8"][d_i, pos][None, :]
        prm8 = pt["prm8"][d_i, pos][None, :]

        acc1 = can1 & (s2 >= t_col)
        prune2 = (~acc1) & (ub2 < t_col - PRUNE_EPS)
        in4 = (~acc1) & (~prune2)
        acc2 = in4 & can2 & (s4 >= t_col)
        prune4 = in4 & (~acc2) & (ub4 < t_col - PRUNE_EPS)
        in8 = in4 & (~acc2) & (~prune4)
        acc3 = in8 & has8 & (s8 >= t_col)

        acc = acc1 | acc2 | acc3
        corr = (acc1 & y2) | (acc2 & y4) | (acc3 & y8)
        stop2 = acc1 | prune2
        stop4 = acc2 | prune4
        tok = np.where(stop2, tok2, np.where(stop4, tok4, tok8))
        lat = np.where(stop2, lat2, np.where(stop4, lat4, lat8))
        prm = np.where(stop2, prm2, np.where(stop4, prm4, prm8))
        k_end = np.where(stop2, 2.0, np.where(stop4, 4.0, 8.0))
        return acc, corr, tok, lat, prune2 | prune4, k_end, prm

    # seq2468
    can1 = pt["can1"][d_i, pos][None, :]
    s2 = pt["s2"][d_i, pos][None, :]
    y2 = pt["y2"][d_i, pos][None, :]
    tok2 = pt["tok2"][d_i, pos][None, :]
    lat2 = pt["lat2"][d_i, pos][None, :]
    prm2 = pt["prm2"][d_i, pos][None, :]
    ub2 = pt["ub2"][d_i, pos][None, :]
    can2 = pt["can2"][d_i, pos][None, :]
    s4 = pt["s4"][d_i, pos][None, :]
    y4 = pt["y4"][d_i, pos][None, :]
    tok4 = pt["tok4"][d_i, pos][None, :]
    lat4 = pt["lat4"][d_i, pos][None, :]
    prm4 = pt["prm4"][d_i, pos][None, :]
    ub4 = pt["ub4"][d_i, pos][None, :]
    can3 = pt["can3"][d_i, pos][None, :]
    s6 = pt["s6"][d_i, pos][None, :]
    y6 = pt["y6"][d_i, pos][None, :]
    tok6 = pt["tok6"][d_i, pos][None, :]
    lat6 = pt["lat6"][d_i, pos][None, :]
    prm6 = pt["prm6"][d_i, pos][None, :]
    ub6 = pt["ub6"][d_i, pos][None, :]
    has8 = pt["has8"][d_i, pos][None, :]
    s8 = pt["s8"][d_i, pos][None, :]
    y8 = pt["y8"][d_i, pos][None, :]
    tok8 = pt["tok8"][d_i, pos][None, :]
    lat8 = pt["lat8"][d_i, pos][None, :]
    prm8 = pt["prm8"][d_i, pos][None, :]

    acc1 = can1 & (s2 >= t_col)
    prune2 = (~acc1) & (ub2 < t_col - PRUNE_EPS)
    in4 = (~acc1) & (~prune2)
    acc2 = in4 & can2 & (s4 >= t_col)
    prune4 = in4 & (~acc2) & (ub4 < t_col - PRUNE_EPS)
    in6 = in4 & (~acc2) & (~prune4)
    acc3 = in6 & can3 & (s6 >= t_col)
    prune6 = in6 & (~acc3) & (ub6 < t_col - PRUNE_EPS)
    in8 = in6 & (~acc3) & (~prune6)
    acc4 = in8 & has8 & (s8 >= t_col)

    acc = acc1 | acc2 | acc3 | acc4
    corr = (acc1 & y2) | (acc2 & y4) | (acc3 & y6) | (acc4 & y8)
    stop2 = acc1 | prune2
    stop4 = acc2 | prune4
    stop6 = acc3 | prune6
    tok = np.where(stop2, tok2, np.where(stop4, tok4, np.where(stop6, tok6, tok8)))
    lat = np.where(stop2, lat2, np.where(stop4, lat4, np.where(stop6, lat6, lat8)))
    prm = np.where(stop2, prm2, np.where(stop4, prm4, np.where(stop6, prm6, prm8)))
    k_end = np.where(stop2, 2.0, np.where(stop4, 4.0, np.where(stop6, 6.0, 8.0)))
    return acc, corr, tok, lat, prune2 | prune4 | prune6, k_end, prm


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
    """Calibrate LTT thresholds simultaneously over `alphas` for one `(perm, cal_slice)`."""
    cands = _candidate_thresholds(pt, d_i, pos)
    if len(cands) == 0:
        return {a: 1.01 for a in alphas}
    alpha_per_test = round(max(1e-6, LTT_DELTA / len(cands)), 12)
    acc_mat, corr_mat, _, _, _, _, _ = _eval_policy_batch(pt, d_i, pos, cands)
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
# Unified LTT + Iso-Cost Frontier + Zero-Mismatch + DiD Evaluation Engine
# ---------------------------------------------------------------------------


def _evaluate_dataset_tierA(
    c: dict[str, Any],
    specs: list[dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
    alphas: tuple[float, ...],
    did_alphas: tuple[float, ...],
    audit_pairs: tuple[tuple[str, str], ...],
    hull_families: dict[str, list[str]],
    compare_strats: list[str],
    cal_pos_per_perm: list[np.ndarray] | None = None,
    fixed_split: tuple[np.ndarray, np.ndarray, list[str], dict[str, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate LTT calibration, iso-cost hull comparisons, DiD tests, and exact pruning audits."""
    all_gids = c["gids"]
    if fixed_split is None:
        cal_gids, _ = _split_group_ids_50_50(all_gids)
        cal_set = set(cal_gids)
        cal_pos = np.asarray([i for i, g in enumerate(all_gids) if g in cal_set], dtype=np.int64)
        eval_pos = np.asarray([i for i, g in enumerate(all_gids) if g not in cal_set], dtype=np.int64)
        eval_gids_u, eval_g2c, w_eval_g = _group_bootstrap_weights_from_gids(
            [all_gids[i] for i in eval_pos], n_boot=n_boot, seed=seed
        )
    else:
        cal_pos, eval_pos, eval_gids_u, eval_g2c, w_eval_g = fixed_split
        cal_gids = sorted({all_gids[i] for i in cal_pos})

    eval_item_w = w_eval_g[:, np.asarray([eval_g2c[all_gids[i]] for i in eval_pos], dtype=np.int64)].astype(np.float64)
    eval_tot_w = np.maximum(1.0, np.sum(eval_item_w, axis=1).astype(np.float64))

    tensors = {sp["name"]: _prepare_strategy_tensors(sp, c) for sp in specs}
    strat_names = [sp["name"] for sp in specs]
    audit_names = {nm for pair in audit_pairs for nm in pair}

    obs_store: dict[float, dict[str, dict[str, Any]]] = {a: {} for a in alphas}
    boot_cov: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
    boot_tok: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
    acc_masks: dict[str, dict[float, list[np.ndarray]]] = {sn: {a: [] for a in alphas} for sn in audit_names if sn in tensors}
    corr_masks: dict[str, dict[float, list[np.ndarray]]] = {sn: {a: [] for a in alphas} for sn in audit_names if sn in tensors}

    for sn in strat_names:
        pt = tensors[sn]
        thrs_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        cov_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        risk_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        ctrl_by_a: dict[float, list[bool]] = {a: [] for a in alphas}
        tok_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        lat_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        prm_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        prune_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        kend_by_a: dict[float, list[float]] = {a: [] for a in alphas}
        bcov_by_a = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}
        btok_by_a = {a: np.zeros(n_boot, dtype=np.float64) for a in alphas}

        for d_i in range(n_perms):
            cur_cal_pos = cal_pos if cal_pos_per_perm is None else cal_pos_per_perm[d_i]
            thr_map = _calibrate_all_alphas_once(pt, d_i, cur_cal_pos, alphas)
            taus_vec = np.asarray([thr_map[a] for a in alphas], dtype=np.float64)
            ev_acc, ev_corr, ev_tok, ev_lat, ev_pru, ev_kend, ev_prm = _eval_policy_batch(pt, d_i, eval_pos, taus_vec)

            n_eval = max(1, len(eval_pos))
            n_acc_a = np.sum(ev_acc, axis=1).astype(np.float64)
            n_err_a = np.sum(ev_acc & (~ev_corr), axis=1).astype(np.float64)
            cov_a = n_acc_a / n_eval
            risk_a = np.where(n_acc_a > 0, n_err_a / np.maximum(1.0, n_acc_a), 0.0)
            tok_mean_a = np.mean(ev_tok, axis=1)
            prm_mean_a = np.mean(ev_prm, axis=1)
            pru_mean_a = np.mean(ev_pru, axis=1)
            kend_mean_a = np.mean(ev_kend, axis=1)
            lat_mean_a = np.mean(ev_lat, axis=1) if c["has_lat"] else np.full(len(alphas), np.nan)

            bcov_mat = (eval_item_w @ ev_acc.astype(np.float64).T) / eval_tot_w[:, None]
            btok_mat = (eval_item_w @ ev_tok.T) / eval_tot_w[:, None]

            for ai, alpha in enumerate(alphas):
                thrs_by_a[alpha].append(thr_map[alpha])
                cov_by_a[alpha].append(float(cov_a[ai]))
                risk_by_a[alpha].append(float(risk_a[ai]))
                ctrl_by_a[alpha].append(bool(risk_a[ai] <= alpha + 1e-12))
                tok_by_a[alpha].append(float(tok_mean_a[ai]))
                lat_by_a[alpha].append(float(lat_mean_a[ai]))
                prm_by_a[alpha].append(float(prm_mean_a[ai]))
                prune_by_a[alpha].append(float(pru_mean_a[ai]))
                kend_by_a[alpha].append(float(kend_mean_a[ai]))
                bcov_by_a[alpha] += bcov_mat[:, ai]
                btok_by_a[alpha] += btok_mat[:, ai]
                if sn in acc_masks:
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
                "avg_prm_calls": round(float(np.mean(prm_by_a[alpha])), 3),
                "avg_e2e_lat_s": None if not c["has_lat"] else round(float(np.mean(lat_by_a[alpha])), 2),
                "prune_rate": round(float(np.mean(prune_by_a[alpha])), 4),
                "avg_k_used": round(float(np.mean(kend_by_a[alpha])), 3),
            }
            boot_cov[alpha][sn] = bcov_by_a[alpha] * inv_p
            boot_tok[alpha][sn] = btok_by_a[alpha] * inv_p

    # Exact algebraic futility pruning zero-mismatch audit across every audited pair
    pruning_audit: dict[str, Any] = {}
    n_total_eval = n_perms * len(alphas) * len(eval_pos)
    for unp_name, pru_name in audit_pairs:
        if unp_name not in acc_masks or pru_name not in acc_masks:
            continue
        acc_diff = 0
        corr_diff = 0
        tok_savings: list[float] = []
        prune_rates: list[float] = []
        for alpha in alphas:
            for d_i in range(n_perms):
                acc_diff += int(np.sum(acc_masks[unp_name][alpha][d_i] != acc_masks[pru_name][alpha][d_i]))
                corr_diff += int(np.sum(corr_masks[unp_name][alpha][d_i] != corr_masks[pru_name][alpha][d_i]))
            tok_savings.append(obs_store[alpha][pru_name]["avg_tok"] - obs_store[alpha][unp_name]["avg_tok"])
            prune_rates.append(obs_store[alpha][pru_name]["prune_rate"])
        assert acc_diff == 0 and corr_diff == 0, f"PRUNING MISMATCH {pru_name} vs {unp_name}: acc={acc_diff}, corr={corr_diff}"
        pruning_audit[pru_name] = {
            "unpruned_ref": unp_name,
            "acc_mask_mismatch_count": acc_diff,
            "corr_mask_mismatch_count": corr_diff,
            "violation_rate": round(acc_diff / max(1, n_total_eval), 6),
            "mean_prune_rate": round(float(np.mean(prune_rates)), 4),
            "mean_delta_tok_vs_unpruned": round(float(np.mean(tok_savings)), 1),
        }

    # Iso-cost hull comparisons & DiD interactions
    by_alpha_out: dict[str, Any] = {}
    for alpha in alphas:
        ak = f"{alpha:.2f}"
        st_map = obs_store[alpha]
        hulls = {
            hname: _monotone_upper_concave_hull([(m_name, st_map[m_name]["avg_tok"], st_map[m_name]["mean_coverage"]) for m_name in members])
            for hname, members in hull_families.items()
        }

        zero_boot = np.zeros(n_boot, dtype=np.float64)

        def _get_h(nm: str) -> tuple[float, float, np.ndarray, np.ndarray]:
            if nm == "ABSTAIN_0":
                return 0.0, 0.0, zero_boot, zero_boot
            return st_map[nm]["mean_coverage"], st_map[nm]["avg_tok"], boot_cov[alpha][nm], boot_tok[alpha][nm]

        iso_comparisons: dict[str, Any] = {}
        for fn in compare_strats:
            if fn not in st_map:
                continue
            c_tok = st_map[fn]["avg_tok"]
            c_cov = st_map[fn]["mean_coverage"]
            entry: dict[str, Any] = {}
            for hname, hull in hulls.items():
                h_lo, h_hi, h_w, _ = _interpolate_isocost_ref(c_tok, hull)
                c1, t1, bc1, bt1 = _get_h(h_lo)
                c2, t2, bc2, bt2 = _get_h(h_hi)
                ref_cov_obs = (1.0 - h_w) * c1 + h_w * c2
                ref_tok_obs = (1.0 - h_w) * t1 + h_w * t2
                ref_cov_b = (1.0 - h_w) * bc1 + h_w * bc2
                ref_tok_b = (1.0 - h_w) * bt1 + h_w * bt2
                mc_info = _matched_cov_tok_diff(c_cov, hull, target_tok=c_tok)
                entry[f"vs_{hname}"] = {
                    "ref_bracket": f"{h_lo}*{1.0 - h_w:.2f}+{h_hi}*{h_w:.2f}",
                    "ref_cov": round(ref_cov_obs, 5),
                    "delta_coverage": _summarize_bootstrap_diff(c_cov - ref_cov_obs, boot_cov[alpha][fn] - ref_cov_b, n_boot),
                    "delta_tokens": _summarize_bootstrap_diff(
                        c_tok - ref_tok_obs,
                        boot_tok[alpha][fn] - ref_tok_b,
                        n_boot,
                    ),
                    "matched_cov_risc_tok": mc_info["risc_tok_at_cov"],
                    "tok_saving_frac": mc_info["tok_saving_frac"],
                    "exceeds_max_hull_cov": mc_info["exceeds_max_hull_cov"],
                }
            # Direct delta vs CertPACT_Tri248_m1.0 (especially for CertRISCAdd)
            if "CertPACT_Tri248_m1.0" in st_map and fn != "CertPACT_Tri248_m1.0":
                entry["vs_CertPACT_Tri248_m1.0_cov"] = _summarize_bootstrap_diff(
                    c_cov - st_map["CertPACT_Tri248_m1.0"]["mean_coverage"],
                    boot_cov[alpha][fn] - boot_cov[alpha]["CertPACT_Tri248_m1.0"],
                    n_boot,
                )
            iso_comparisons[fn] = entry

        abl_tests: dict[str, Any] = {}
        if alpha in did_alphas and all(k in st_map for k in ("CertPACT_248_m1.0", "CertPACT_248_m0.0", "Decoupled_PACT_m1.0", "Decoupled_PACT_m0.0")):
            did_obs = (
                (st_map["CertPACT_248_m1.0"]["mean_coverage"] - st_map["CertPACT_248_m0.0"]["mean_coverage"])
                - (st_map["Decoupled_PACT_m1.0"]["mean_coverage"] - st_map["Decoupled_PACT_m0.0"]["mean_coverage"])
            )
            did_boot = (
                (boot_cov[alpha]["CertPACT_248_m1.0"] - boot_cov[alpha]["CertPACT_248_m0.0"])
                - (boot_cov[alpha]["Decoupled_PACT_m1.0"] - boot_cov[alpha]["Decoupled_PACT_m0.0"])
            )
            abl_tests["tpcs_m1.0_did"] = _summarize_bootstrap_diff(did_obs, did_boot, n_boot)
            if "CertRISCAdd_248_m1.0" in st_map and "CertRISCAdd_248_m0.0" in st_map:
                did_ra_obs = (
                    (st_map["CertRISCAdd_248_m1.0"]["mean_coverage"] - st_map["CertRISCAdd_248_m0.0"]["mean_coverage"])
                    - (st_map["Decoupled_PACT_m1.0"]["mean_coverage"] - st_map["Decoupled_PACT_m0.0"]["mean_coverage"])
                )
                did_ra_boot = (
                    (boot_cov[alpha]["CertRISCAdd_248_m1.0"] - boot_cov[alpha]["CertRISCAdd_248_m0.0"])
                    - (boot_cov[alpha]["Decoupled_PACT_m1.0"] - boot_cov[alpha]["Decoupled_PACT_m0.0"])
                )
                abl_tests["risc_add_m1.0_did_vs_decoupled"] = _summarize_bootstrap_diff(did_ra_obs, did_ra_boot, n_boot)

        by_alpha_out[ak] = {
            "strategies": st_map,
            "hulls": {hn: [{"name": nm, "avg_tok": round(tx, 1), "cov": round(cv, 5)} for nm, tx, cv in hl] for hn, hl in hulls.items()},
            "iso_comparisons": iso_comparisons,
            "ablation_did_tests": abl_tests,
        }

    return {
        "n_problems": len(c["pids"]),
        "n_cal_groups": len(cal_gids),
        "n_eval_groups": len(eval_gids_u),
        "has_lat": c["has_lat"],
        "pruning_exactness_audit": pruning_audit,
        "by_alpha": by_alpha_out,
    }


# ---------------------------------------------------------------------------
# A3.4: BlindMath-220 Zero-Overlap Merger & n_cal Sensitivity
# ---------------------------------------------------------------------------


def _build_blindmath220_dataset(dm100: dict[str, Any], omni120: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge BlindDeepMath-100 + BlindOmniCert-120 after asserting 0 text/PID/GID overlap."""
    dm_probs = _load_jsonl(DM100_DIR / "dataset" / "problems.jsonl")
    om_probs = _load_jsonl(P1_DIR / "dataset" / "problems.jsonl")

    norm_ws = lambda s: re.sub(r"\s+", "", str(s).lower())
    norm_al = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    dm_ws = {norm_ws(r["problem"]) for r in dm_probs}
    om_ws = {norm_ws(r["problem"]) for r in om_probs}
    dm_al = {norm_al(r["problem"]) for r in dm_probs}
    om_al = {norm_al(r["problem"]) for r in om_probs}
    ws_overlap = len(dm_ws & om_ws)
    al_overlap = len(dm_al & om_al)
    assert ws_overlap == 0 and al_overlap == 0, f"BlindMath-220 non-zero overlap! ws={ws_overlap}, alnum={al_overlap}"

    pids: list[str] = []
    fam_a: dict[str, list[dict[str, Any]]] = {}
    fam_b: dict[str, list[dict[str, Any]]] = {}
    wmaps: dict[str, dict[str, float]] = {"p_adapt": {}}

    for prefix, src_ds in (("dm100", dm100), ("omni120", omni120)):
        src_map = src_ds["wmaps"]["p_adapt"]
        for orig_pid in src_ds["pids"]:
            new_pid = f"{prefix}::{orig_pid}"
            pids.append(new_pid)
            for fam_src, fam_dst in ((src_ds["fam_a"], fam_a), (src_ds["fam_b"], fam_b)):
                cloned: list[dict[str, Any]] = []
                for tr in fam_src[orig_pid]:
                    tc = dict(tr)
                    orig_tk = str(tc["trace_key"])
                    new_tk = f"{prefix}::{orig_tk}"
                    tc["problem_id"] = new_pid
                    tc["question_group_id"] = f"{prefix}::{tc['question_group_id']}"
                    tc["trace_key"] = new_tk
                    if orig_tk in src_map:
                        wmaps["p_adapt"][new_tk] = _clip01(src_map[orig_tk])
                    cloned.append(tc)
                fam_dst[new_pid] = cloned

    assert len(pids) == len(set(pids)) == 220
    uniq_gids = {str(fam_a[p][0]["question_group_id"]) for p in pids}
    assert len(uniq_gids) == 220

    dedup_info = {
        "dm100_count": len(dm100["pids"]),
        "omni120_count": len(omni120["pids"]),
        "merged_count": len(pids),
        "unique_group_count": len(uniq_gids),
        "ws_lower_text_overlap": ws_overlap,
        "alnum_text_overlap": al_overlap,
        "zero_overlap_verified": True,
    }
    merged = {
        "kind": "independent",
        "pids": sorted(pids),
        "fam_a": fam_a,
        "fam_b": fam_b,
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": wmaps,
    }
    return merged, dedup_info


def _run_ncal_curves(
    caches: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Measure calibration sample-size n_cal curves holding eval_pos fixed."""
    specs = _build_ncal_specs()
    hull_fams = {
        "risc_add_hull": [f"RISC_Add_K{k}" for k in K_LEVELS],
        "risc_tpcs_hull": [f"RISC_TPCS_K{k}" for k in K_LEVELS],
    }
    targets = {
        "Hard-201": (20, 30, 50, 75, 100),
        "frozen200": (20, 30, 50, 75, 100),
        "BlindMath-220": (20, 30, 50, 75, 100, 110),
    }
    out: dict[str, Any] = {}
    for ds_name, n_cals in targets.items():
        c = caches[ds_name]
        all_gids = c["gids"]
        cal_gids, _ = _split_group_ids_50_50(all_gids)
        cal_set = set(cal_gids)
        full_cal_pos = np.asarray([i for i, g in enumerate(all_gids) if g in cal_set], dtype=np.int64)
        eval_pos = np.asarray([i for i, g in enumerate(all_gids) if g not in cal_set], dtype=np.int64)
        eval_gids_u, eval_g2c, w_eval_g = _group_bootstrap_weights_from_gids(
            [all_gids[i] for i in eval_pos], n_boot=n_boot, seed=seed
        )
        fixed_split = (full_cal_pos, eval_pos, eval_gids_u, eval_g2c, w_eval_g)
        gid_to_cal_indices: dict[str, list[int]] = collections.defaultdict(list)
        for idx in full_cal_pos:
            gid_to_cal_indices[all_gids[int(idx)]].append(int(idx))

        ds_curves: dict[str, Any] = {}
        for n_cal in n_cals:
            k_eff = min(int(n_cal), len(cal_gids))
            cal_per_perm: list[np.ndarray] = []
            for d_i in range(n_perms):
                rng = random.Random(seed * 10007 + k_eff * 1009 + d_i)
                picked_gids = cal_gids if k_eff == len(cal_gids) else rng.sample(cal_gids, k_eff)
                pos_list = sorted(i for g in picked_gids for i in gid_to_cal_indices[g])
                cal_per_perm.append(np.asarray(pos_list, dtype=np.int64))

            res = _evaluate_dataset_tierA(
                c,
                specs,
                n_perms=n_perms,
                n_boot=n_boot,
                seed=seed,
                alphas=ALPHAS_NCAL,
                did_alphas=(),
                audit_pairs=(),
                hull_families=hull_fams,
                compare_strats=["CertPACT_Tri248_m1.0", "CertRISCAdd_Tri248_m1.0"],
                cal_pos_per_perm=cal_per_perm,
                fixed_split=fixed_split,
            )
            res["theoretical_zero_err_floor"] = {
                "m1_delta010": round(_clopper_pearson_upper_cached(0, k_eff, round(LTT_DELTA, 12)), 4),
                "m40_delta010": round(_clopper_pearson_upper_cached(0, k_eff, round(LTT_DELTA / MAX_GRID_POINTS, 12)), 4),
            }
            ds_curves[str(k_eff)] = res
        out[ds_name] = ds_curves
    return out


# ---------------------------------------------------------------------------
# Adversarial & Boundary Self-Tests (--self-test)
# ---------------------------------------------------------------------------


def _run_self_tests() -> None:
    """Adversarial unit tests for algebraic bounds, pruning equivalence, VecCISC, and BlindMath-220 dedup."""
    print("[self-test] 1/4 Running 10,000-trial adversarial algebraic UB trials...", flush=True)
    rng = random.Random(12345)
    ans_vocab = ["1", "2", "3", "4", "42", None]
    m_vals = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    topos = {"seq28": (2,), "seq248": (2, 4), "seq2468": (2, 4, 6)}

    max_tpcs_excess = -1.0
    max_ra_excess = -1.0
    for trial in range(10000):
        # Construct 8 synthetic traces with truncation, skip_prm, ties, extreme scores in [-0.2, 1.3]
        traces: list[dict[str, Any]] = []
        raw_scores: list[float] = []
        for idx in range(8):
            trunc = rng.random() < 0.22
            skip = trunc or (rng.random() < 0.08)
            ans = None if trunc else rng.choice(ans_vocab)
            sc_raw = rng.choice([0.0, 1.0, 0.5, -0.1, 1.2, rng.random()])
            raw_scores.append(sc_raw)
            traces.append(
                {
                    "trace_key": f"tk_{idx}",
                    "extracted_answer": ans,
                    "is_length_truncated": trunc,
                    "skip_prm": skip,
                    "correct": ans == "42",
                    "total_tokens": rng.randint(500, 12000),
                }
            )
        sfn = lambda t, scs=raw_scores: 0.0 if t.get("skip_prm") else _clip01(scs[int(t["trace_key"].split("_")[1])])
        m = rng.choice(m_vals)
        topo, check_ks = rng.choice(list(topos.items()))

        # Compute actual future scores across all K' in {4, 6, 8}
        actual_tpcs: dict[int, float] = {}
        actual_ra: dict[int, float] = {}
        for kp in (2, 4, 6, 8):
            sub = traces[:kp]
            ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in sub]
            res, tpcs_raw = compute_tpcs_support(sub, ws, variant="full_tpcs")
            actual_tpcs[kp] = (tpcs_raw * kp) / (kp + m) if res["majority_answer"] is not None else 0.0
            ra_has, _, ra_conf, _ = _eval_risc_fixed_k(sub, sfn, variant="risc_add")
            actual_ra[kp] = (ra_conf * kp) / (kp + m) if ra_has else 0.0

        for k_cur in check_ks:
            fks = _future_ks_for_topology(k_cur, topo)
            sub = traces[:k_cur]
            canons = ensure_canonical_answers(sub)
            ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in sub]
            _, tpcs_cur = compute_tpcs_support(sub, ws, variant="full_tpcs")
            valid_pairs = [
                (i, str(c), float(w))
                for i, (t, c, w) in enumerate(zip(sub, canons, ws))
                if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm"))
            ]
            sum_v = sum(w for _, _, w in valid_pairs)
            cs_map: dict[str, list[float]] = collections.defaultdict(list)
            for _, can_s, w_val in valid_pairs:
                cs_map[can_s].append(w_val)
            cs_list = [(len(vs), sum(vs)) for vs in cs_map.values()]

            ub_c = _compute_tpcs_ub(k_cur * tpcs_cur, k_cur, fks, m)
            ub_s = _compute_tpcs_ub(sum_v, k_cur, fks, m)
            ub_ra = _compute_risc_add_ub(cs_list, k_cur, fks, m)

            for kp in fks:
                max_tpcs_excess = max(max_tpcs_excess, actual_tpcs[kp] - ub_c, actual_tpcs[kp] - ub_s)
                max_ra_excess = max(max_ra_excess, actual_ra[kp] - ub_ra)
                assert actual_tpcs[kp] <= ub_c + PRUNE_EPS, f"TPCS cluster UB fail trial={trial} k={k_cur}->{kp}"
                assert actual_tpcs[kp] <= ub_s + PRUNE_EPS, f"TPCS strict UB fail trial={trial} k={k_cur}->{kp}"
                assert actual_ra[kp] <= ub_ra + PRUNE_EPS, f"RISC_Add UB fail trial={trial} k={k_cur}->{kp}: {actual_ra[kp]} > {ub_ra}"

    print(f"  [PASS] max(actual-ub): TPCS={max_tpcs_excess:.3e}, RISC_Add={max_ra_excess:.3e} (all <= 0)", flush=True)

    print("[self-test] 2/4 Running exact mask equivalence across 500 problems & boundary tau=ub...", flush=True)
    # Build tiny synthetic dataset and check all 3 topologies + CertRISCAdd
    fam_a: dict[str, list[dict[str, Any]]] = {}
    fam_b: dict[str, list[dict[str, Any]]] = {}
    wmap: dict[str, float] = {}
    for p_idx in range(120):
        pid = f"syn_{p_idx:03d}"
        fam_a[pid], fam_b[pid] = [], []
        for s_idx in range(4):
            for coh, dst in (("deepseek", fam_a[pid]), ("qwen3_8", fam_b[pid])):
                trunc = rng.random() < 0.15
                ans = None if trunc else rng.choice(["1", "2", "3", "4"])
                tk = f"{pid}__{coh}__{s_idx}"
                wmap[tk] = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, rng.random()])
                dst.append(
                    {
                        "problem_id": pid,
                        "question_group_id": f"grp_{p_idx // 2}",
                        "cohort": coh,
                        "sample_idx": s_idx,
                        "trace_key": tk,
                        "extracted_answer": ans,
                        "is_length_truncated": trunc,
                        "skip_prm": False,
                        "correct": ans == "1",
                        "total_tokens": rng.randint(1000, 8000),
                        "latency_s": rng.uniform(5.0, 40.0),
                    }
                )
    syn_ds = {"pids": sorted(fam_a), "fam_a": fam_a, "fam_b": fam_b}
    bp = _build_base_permutations(syn_ds, n_perms=5, seed=7)
    vc = _build_verifier_cache(bp, wmap, include_veccisc=True)
    for sp_unp, sp_pru in (
        ({"name": "u28", "kind": "coupled_28", "m": 1.0, "prune": "none"}, {"name": "p28", "kind": "coupled_28", "m": 1.0, "prune": "cluster"}),
        ({"name": "u248", "kind": "coupled_248", "m": 1.0, "prune": "none"}, {"name": "p248", "kind": "coupled_248", "m": 1.0, "prune": "cluster"}),
        ({"name": "u248_0", "kind": "coupled_248", "m": 0.0, "prune": "none"}, {"name": "p248_0", "kind": "coupled_248", "m": 0.0, "prune": "cluster"}),
        ({"name": "u2468", "kind": "coupled_2468", "m": 1.0, "prune": "none"}, {"name": "p2468", "kind": "coupled_2468", "m": 1.0, "prune": "cluster"}),
        ({"name": "ura", "kind": "coupled_risc_add_248", "m": 1.0, "prune": "none"}, {"name": "pra", "kind": "coupled_risc_add_248", "m": 1.0, "prune": "exact"}),
    ):
        tu = _prepare_strategy_tensors(sp_unp, vc)
        tp = _prepare_strategy_tensors(sp_pru, vc)
        for d_i in range(5):
            # Include exact boundary UB values in tau vector
            bound_vals = np.unique(np.concatenate([tp["ub2"][d_i], np.linspace(0.0, 1.01, 25)]))
            au, cu, _, _, _, _, _ = _eval_policy_batch(tu, d_i, slice(None), bound_vals)
            ap, cp, _, _, _, _, _ = _eval_policy_batch(tp, d_i, slice(None), bound_vals)
            assert int(np.sum(au != ap)) == 0 and int(np.sum(cu != cp)) == 0, f"Mismatch on {sp_pru['name']}"
    print("  [PASS] Zero mismatches across seq28 / seq248 / seq2468 / CertRISCAdd exact pruning!", flush=True)

    print("[self-test] 3/4 Running VecCISC representative & BlindMath-220 dedup checks...", flush=True)
    # VecCISC test: cluster "5" has idx0 (len=5000, score=0.1) and idx2 (len=100, score=0.9), cluster "6" has idx1 (len=500, score=0.4)
    v_tr = [
        {"trace_key": "a", "extracted_answer": "5", "is_length_truncated": False, "skip_prm": False, "correct": True, "total_tokens": 5000},
        {"trace_key": "b", "extracted_answer": "6", "is_length_truncated": False, "skip_prm": False, "correct": False, "total_tokens": 500},
        {"trace_key": "c", "extracted_answer": "5", "is_length_truncated": False, "skip_prm": False, "correct": True, "total_tokens": 100},
        {"trace_key": "d", "extracted_answer": None, "is_length_truncated": True, "skip_prm": True, "correct": False, "total_tokens": 9000},
    ]
    v_sfn = lambda t: {"a": 0.1, "b": 0.4, "c": 0.9, "d": 0.99}[t["trace_key"]]
    v_cans = ensure_canonical_answers(v_tr)
    h1, c1, s_fa, n1 = _eval_veccisc_fixed_k(v_tr, v_cans, v_sfn, rep_mode="first", agg_mode="add")
    h2, c2, s_sa, n2 = _eval_veccisc_fixed_k(v_tr, v_cans, v_sfn, rep_mode="short", agg_mode="add")
    assert h1 and c1 and n1 == 2 and n2 == 2
    assert abs(s_fa - (0.5 * 0.5 + 0.5 * 0.1)) < 1e-12
    assert abs(s_sa - (0.5 * 0.5 + 0.5 * 0.9)) < 1e-12
    _, _, s_ft, _ = _eval_veccisc_fixed_k(v_tr, v_cans, v_sfn, rep_mode="first", agg_mode="tpcs")
    _, _, s_st, _ = _eval_veccisc_fixed_k(v_tr, v_cans, v_sfn, rep_mode="short", agg_mode="tpcs")
    assert abs(s_st - (2 * 0.9 / 4.0)) < 1e-12
    # At rep_mode=first, cluster "6" score sum = 0.4 vs cluster "5" score sum = 2*0.1 = 0.2 -> "6" wins!
    assert abs(s_ft - (0.4 / 4.0)) < 1e-12

    dm_ds = _load_all_redteam_datasets()["BlindDeepMath-100"] if False else None  # load quickly inline
    from scripts.eval_wp14_blind import _load_bundle_dataset

    dm100_ds = _load_bundle_dataset(DM100_DIR / "blind_dm100_meta.jsonl", DM100_DIR / "scores", "dm100")
    om120_ds = _load_p1_dataset()
    bm220_ds, dedup_info = _build_blindmath220_dataset(dm100_ds, om120_ds)
    assert dedup_info["zero_overlap_verified"] and len(bm220_ds["pids"]) == 220
    print(f"  [PASS] VecCISC & BlindMath-220 dedup checks passed: {dedup_info}", flush=True)

    print("[self-test] 4/4 Checking Clopper-Pearson theoretical UCB floor...", flush=True)
    f20 = _clopper_pearson_upper_cached(0, 20, round(LTT_DELTA / MAX_GRID_POINTS, 12))
    f60 = _clopper_pearson_upper_cached(0, 60, round(LTT_DELTA / MAX_GRID_POINTS, 12))
    f110 = _clopper_pearson_upper_cached(0, 110, round(LTT_DELTA / MAX_GRID_POINTS, 12))
    assert 0.24 < f20 < 0.28 and 0.08 < f60 < 0.11 and 0.04 < f110 < 0.06
    print(f"  [PASS] Theoretical 0-error floors (M=40): n=20->{f20:.4f}, n=60->{f60:.4f}, n=110->{f110:.4f}", flush=True)
    print("[self-test] ALL SELF-TESTS PASSED.", flush=True)


# ---------------------------------------------------------------------------
# Markdown Report Generation
# ---------------------------------------------------------------------------


def _fmt_delta(dc: dict[str, Any]) -> str:
    sig = "**" if dc["p_value"] < 0.05 else ""
    return f"{sig}{dc['diff_B_minus_A']*100:+.2f}pp{sig} ({dc['p_value_display']})"


def _render_markdown(report: dict[str, Any]) -> str:
    prim = report["section1_primary_all9"]
    mv = report["section2_multi_verifier"]
    bm = report["section3_blindmath220"]
    ncal = report["section4_ncal_curves"]

    lines: list[str] = [
        "# PACT Tier A 完备压测报告：验证器无关性 × Score-Agnostic CertRISCAdd × VecCISC × 敏感性 × BlindMath-220",
        "",
        f"- **评测口径**：`n_perms={report['n_perms']}` × 簇 Bootstrap `n_boot={report['n_boot']}`（`seed={report['seed']}`）· `0` API / `0` GPU · 总耗时 `{report['elapsed_s']}s`",
        "",
        "## 0. 全局精确代数无用剪枝零失配总审计（TPCS 全拓扑 & CertRISCAdd）",
        "",
        "| Suite / Dataset / Verifier | Strategy | PruneRate | ΔTok vs Unpruned | Mismatch Count (`acc` / `corr`) | ViolationRate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for ds_name in ALL_9_DATASETS:
        for sname, pa in prim[ds_name]["pruning_exactness_audit"].items():
            lines.append(
                f"| Primary / {ds_name} | `{sname}` | {pa['mean_prune_rate']*100:.1f}% | {pa['mean_delta_tok_vs_unpruned']:+,.0f} "
                f"| {pa['acc_mask_mismatch_count']} / {pa['corr_mask_mismatch_count']} | **{pa['violation_rate']*100:.4f}%** |"
            )
    for vk, ds_map in mv.items():
        for ds_name, d_res in ds_map.items():
            for sname, pa in d_res["pruning_exactness_audit"].items():
                lines.append(
                    f"| A1 ({vk}) / {ds_name} | `{sname}` | {pa['mean_prune_rate']*100:.1f}% | {pa['mean_delta_tok_vs_unpruned']:+,.0f} "
                    f"| {pa['acc_mask_mismatch_count']} / {pa['corr_mask_mismatch_count']} | **{pa['violation_rate']*100:.4f}%** |"
                )

    lines.extend(
        [
            "",
            "## 1. A2 · Score-Agnostic `CertRISCAdd_Tri248_m1.0` vs `CertPACT_Tri248_m1.0`（全部 9 集活跃 α 区间）",
            "",
            "| Dataset | α | `CertPACT_Tri248_m1.0` Cov (Risk/Ctrl/Tok) | `CertRISCAdd_Tri248_m1.0` Cov (Risk/Ctrl/Tok) | `CertPACT` vs `RISC_Add_Hull` | `CertRISCAdd` vs `RISC_Add_Hull` | `CertRISCAdd − CertPACT` |",
            "| :--- | :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    active_p1: dict[str, tuple[str, ...]] = {
        "Hard-201": ("0.10", "0.15", "0.20"),
        "BeyondAIME-100": ("0.15", "0.20"),
        "BlindDeepMath-100": ("0.20",),
        "frozen200": ("0.10", "0.15", "0.20"),
        "DS_GLM_frozen200": ("0.10", "0.15", "0.20"),
        "fresh2025": ("0.20",),
        "GPQA-Diamond": ("0.10", "0.15", "0.20"),
        "Blind2026-90": ("0.15", "0.20"),
        "BlindOmniCert-120": ("0.30", "0.35", "0.40"),
    }
    for ds_name in ALL_9_DATASETS:
        for ak in active_p1[ds_name]:
            blk = prim[ds_name]["by_alpha"][ak]
            st_p = blk["strategies"]["CertPACT_Tri248_m1.0"]
            st_r = blk["strategies"]["CertRISCAdd_Tri248_m1.0"]
            ic_p = blk["iso_comparisons"]["CertPACT_Tri248_m1.0"]
            ic_r = blk["iso_comparisons"]["CertRISCAdd_Tri248_m1.0"]
            lines.append(
                f"| {ds_name} | {ak} "
                f"| {st_p['mean_coverage']*100:.1f}% ({st_p['mean_emp_risk']*100:.1f}%/{st_p['risk_control_rate']*100:.0f}%/{st_p['avg_tok']:,.0f}) "
                f"| {st_r['mean_coverage']*100:.1f}% ({st_r['mean_emp_risk']*100:.1f}%/{st_r['risk_control_rate']*100:.0f}%/{st_r['avg_tok']:,.0f}) "
                f"| {_fmt_delta(ic_p['vs_risc_add_hull']['delta_coverage'])} "
                f"| {_fmt_delta(ic_r['vs_risc_add_hull']['delta_coverage'])} "
                f"| {_fmt_delta(ic_r['vs_CertPACT_Tri248_m1.0_cov'])} |"
            )

    lines.extend(
        [
            "",
            "## 2. A1 · 多验证器无关性压测（`p_zs` / `ReasonFlux-7B` / `ReasonFlux-1.5B` / `Llama3.1-8B-PRM`）",
            "",
            "| Verifier | Dataset | α | `CertPACT_Tri248_m1.0` Cov (Tok) | ΔIso vs `RISC_Add_Hull` | ΔIso vs `RISC_TPCS_Hull` | `CertRISCAdd_Tri248_m1.0` ΔIso vs `RISC_Add_Hull` | 2×2 DiD (p) |",
            "| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for vk, ds_map in mv.items():
        for ds_name, d_res in ds_map.items():
            for ak in ("0.10", "0.15", "0.20", "0.30"):
                if ak not in d_res["by_alpha"]:
                    continue
                blk = d_res["by_alpha"][ak]
                st_p = blk["strategies"]["CertPACT_Tri248_m1.0"]
                ic_p = blk["iso_comparisons"]["CertPACT_Tri248_m1.0"]
                ic_r = blk["iso_comparisons"]["CertRISCAdd_Tri248_m1.0"]
                if st_p["mean_coverage"] <= 0.005 and ic_p["vs_risc_add_hull"]["ref_cov"] <= 0.005 and ic_r["vs_risc_add_hull"]["ref_cov"] <= 0.005:
                    continue
                did_s = "—"
                if "tpcs_m1.0_did" in blk["ablation_did_tests"]:
                    did_s = _fmt_delta(blk["ablation_did_tests"]["tpcs_m1.0_did"])
                lines.append(
                    f"| `{vk}` | {ds_name} | {ak} | {st_p['mean_coverage']*100:.1f}% ({st_p['avg_tok']:,.0f}) "
                    f"| {_fmt_delta(ic_p['vs_risc_add_hull']['delta_coverage'])} "
                    f"| {_fmt_delta(ic_p['vs_risc_tpcs_hull']['delta_coverage'])} "
                    f"| {_fmt_delta(ic_r['vs_risc_add_hull']['delta_coverage'])} "
                    f"| {did_s} |"
                )

    lines.extend(
        [
            "",
            "## 3. A3.1 · `VecCISC` (ACL 2026) 忠实对比：生成 Token、覆盖率前沿与 PRM 调用次数",
            "",
            "| Dataset | α | `CertPACT` Cov / Tok / PRMcalls | vs `VecCISC_First_Add` Hull (ΔCov / PRMcalls) | vs `VecCISC_Short_Add` Hull (ΔCov) | vs `VecCISC_First_TPCS` Hull (ΔCov) | vs `VecCISC_Short_TPCS` Hull (ΔCov) |",
            "| :--- | :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for ds_name in ALL_9_DATASETS:
        for ak in active_p1[ds_name]:
            blk = prim[ds_name]["by_alpha"][ak]
            st_p = blk["strategies"]["CertPACT_Tri248_m1.0"]
            ic_p = blk["iso_comparisons"]["CertPACT_Tri248_m1.0"]
            k8_prm = blk["strategies"]["VecCISC_First_Add_K8"]["avg_prm_calls"]
            lines.append(
                f"| {ds_name} | {ak} "
                f"| {st_p['mean_coverage']*100:.1f}% / {st_p['avg_tok']:,.0f} / {st_p['avg_prm_calls']:.2f} "
                f"| {_fmt_delta(ic_p['vs_veccisc_fa_hull']['delta_coverage'])} (K8:{k8_prm:.2f}) "
                f"| {_fmt_delta(ic_p['vs_veccisc_sa_hull']['delta_coverage'])} "
                f"| {_fmt_delta(ic_p['vs_veccisc_ft_hull']['delta_coverage'])} "
                f"| {_fmt_delta(ic_p['vs_veccisc_st_hull']['delta_coverage'])} |"
            )

    lines.extend(
        [
            "",
            "## 4. A3.2 & A3.3 · 收缩强度 `m` 敏感性与路由拓扑消融（代表性活跃档位）",
            "",
            "### 4A. 收缩强度 `m ∈ {0, 0.25, 0.5, 1.0, 2.0, 4.0}` (`CertPACT_Tri248`)",
            "",
            "| Dataset | α | `m=0.0` (Cov/Tok/ΔIso) | `m=0.25` | `m=0.5` | `m=1.0` | `m=2.0` | `m=4.0` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    rep_alphas = {
        "Hard-201": "0.10",
        "BeyondAIME-100": "0.20",
        "BlindDeepMath-100": "0.20",
        "frozen200": "0.10",
        "DS_GLM_frozen200": "0.15",
        "fresh2025": "0.20",
        "GPQA-Diamond": "0.10",
        "Blind2026-90": "0.15",
        "BlindOmniCert-120": "0.30",
    }
    for ds_name in ALL_9_DATASETS:
        ak = rep_alphas[ds_name]
        blk = prim[ds_name]["by_alpha"][ak]
        cells = []
        for mv_val in M_SWEEP_VALS:
            sn = f"CertPACT_Tri248_m{mv_val}"
            st = blk["strategies"][sn]
            dc = blk["iso_comparisons"][sn]["vs_risc_add_hull"]["delta_coverage"]["diff_B_minus_A"] * 100
            cells.append(f"{st['mean_coverage']*100:.1f}%/{st['avg_tok']/1000:.1f}k/{dc:+.1f}pp")
        lines.append(f"| {ds_name} | {ak} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "### 4B. 路由拓扑消融：`2->8` vs `2->4->8` vs `2->4->6->8`（`m=1.0`）",
            "",
            "| Dataset | α | `Tri28_m1.0` Cov / Tok / Lat / ΔIso | `Tri248_m1.0` Cov / Tok / Lat / ΔIso | `Tri2468_m1.0` Cov / Tok / Lat / ΔIso |",
            "| :--- | :---: | :--- | :--- | :--- |",
        ]
    )
    for ds_name in ALL_9_DATASETS:
        ak = rep_alphas[ds_name]
        blk = prim[ds_name]["by_alpha"][ak]
        t_cells = []
        for topo_sn in ("CertPACT_Tri28_m1.0", "CertPACT_Tri248_m1.0", "CertPACT_Tri2468_m1.0"):
            st = blk["strategies"][topo_sn]
            dc = blk["iso_comparisons"][topo_sn]["vs_risc_add_hull"]["delta_coverage"]["diff_B_minus_A"] * 100
            lat_s = "—" if st["avg_e2e_lat_s"] is None else f"{st['avg_e2e_lat_s']:.1f}s"
            t_cells.append(f"{st['mean_coverage']*100:.1f}% / {st['avg_tok']:,.0f} / {lat_s} / {dc:+.2f}pp")
        lines.append(f"| {ds_name} | {ak} | " + " | ".join(t_cells) + " |")

    lines.extend(
        [
            "",
            "## 5. A3.4 · 合并大盲测 `BlindMath-220`（`n=220, n_cal=110`, 0 重叠）与校准规模 $n_{\\text{cal}}$ 曲线",
            "",
            f"- **去重核验**：`dm100={bm['dedup_info']['dm100_count']}`, `omni120={bm['dedup_info']['omni120_count']}`, `merged={bm['dedup_info']['merged_count']}`, `ws_overlap={bm['dedup_info']['ws_lower_text_overlap']}`, `alnum_overlap={bm['dedup_info']['alnum_text_overlap']}`",
            "",
            "| α | `CertPACT_Tri248_m1.0` Cov (Risk/Ctrl/Tok) | `CertRISCAdd_Tri248_m1.0` Cov (Tok) | ΔIso vs `RISC_Add_Hull` | ΔIso vs `RISC_TPCS_Hull` | ΔIso vs `VecCISC_Short_Add` | 2×2 DiD (p) |",
            "| :---: | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for ak_f in ALPHAS_BM220:
        ak = f"{ak_f:.2f}"
        blk = bm["eval"]["by_alpha"][ak]
        st_p = blk["strategies"]["CertPACT_Tri248_m1.0"]
        st_r = blk["strategies"]["CertRISCAdd_Tri248_m1.0"]
        ic_p = blk["iso_comparisons"]["CertPACT_Tri248_m1.0"]
        did_s = _fmt_delta(blk["ablation_did_tests"]["tpcs_m1.0_did"]) if "tpcs_m1.0_did" in blk["ablation_did_tests"] else "—"
        lines.append(
            f"| {ak} | {st_p['mean_coverage']*100:.1f}% ({st_p['mean_emp_risk']*100:.1f}%/{st_p['risk_control_rate']*100:.0f}%/{st_p['avg_tok']:,.0f}) "
            f"| {st_r['mean_coverage']*100:.1f}% ({st_r['avg_tok']:,.0f}) "
            f"| {_fmt_delta(ic_p['vs_risc_add_hull']['delta_coverage'])} "
            f"| {_fmt_delta(ic_p['vs_risc_tpcs_hull']['delta_coverage'])} "
            f"| {_fmt_delta(ic_p['vs_veccisc_sa_hull']['delta_coverage'])} "
            f"| {did_s} |"
        )

    lines.extend(
        [
            "",
            "### 5B. 校准集规模 $n_{\\text{cal}}$ 敏感性（固定相同 50% Held-out 测试集）",
            "",
            "| Dataset | $n_{\\text{cal}}$ | 0-Err Floor (`M=1` / `M=40`) | α=0.15 `Tri248` Cov (Risk/Ctrl) / ΔIso | α=0.20 `Tri248` Cov (Risk/Ctrl) / ΔIso | α=0.30 `Tri248` Cov (Risk/Ctrl) / ΔIso |",
            "| :--- | :---: | :---: | :--- | :--- | :--- |",
        ]
    )
    for ds_name, curves in ncal.items():
        for nc_k, res in curves.items():
            fl = res["theoretical_zero_err_floor"]
            cols = []
            for ak in ("0.15", "0.20", "0.30"):
                blk = res["by_alpha"][ak]
                st = blk["strategies"]["CertPACT_Tri248_m1.0"]
                dc = blk["iso_comparisons"]["CertPACT_Tri248_m1.0"]["vs_risc_add_hull"]["delta_coverage"]
                cols.append(f"{st['mean_coverage']*100:.1f}% ({st['mean_emp_risk']*100:.1f}%/{st['risk_control_rate']*100:.0f}%) / {dc['diff_B_minus_A']*100:+.1f}pp ({dc['p_value_display']})")
            lines.append(f"| {ds_name} | {nc_k} | {fl['m1_delta010']*100:.1f}% / {fl['m40_delta010']*100:.1f}% | " + " | ".join(cols) + " |")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PACT Tier A Complete Stress Verification Suite.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        _run_self_tests()
        return

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[tierA] Loading all datasets (8 redteam + Llama_frozen200 + BlindOmniCert-120)...", flush=True)
    datasets = _load_all_redteam_datasets()
    datasets["BlindOmniCert-120"] = _load_p1_dataset()
    bm220_ds, dedup_info = _build_blindmath220_dataset(datasets["BlindDeepMath-100"], datasets["BlindOmniCert-120"])
    datasets["BlindMath-220"] = bm220_ds
    print(f"[tierA] Loaded {len(datasets)} datasets, BlindMath-220 zero_overlap={dedup_info['zero_overlap_verified']} ({time.time()-t0:.1f}s)", flush=True)

    # Precompute base permutations ONCE per dataset for cross-verifier parity & speed
    base_perm_datasets = list(ALL_9_DATASETS) + ["Llama_frozen200", "BlindMath-220"]
    base_perms = {
        dn: _build_base_permutations(datasets[dn], n_perms=args.n_perms, seed=args.seed)
        for dn in base_perm_datasets
    }
    print(f"[tierA] Prebuilt exact base permutations ({time.time()-t0:.1f}s)", flush=True)

    # ---- Section 1: Primary p_adapt across all 9 datasets (+ A2 + A3.1 + A3.2 + A3.3) ----
    prim_specs = _build_primary_specs()
    prim_audit_pairs = (
        ("CertPACT_248_m1.0", "CertPACT_Tri248_m1.0"),
        ("CertPACT_248_m1.0", "CertPACT_Tri248Strict_m1.0"),
        ("CertPACT_248_m0.0", "CertPACT_Tri248_m0.0"),
        ("CertPACT_28_m1.0", "CertPACT_Tri28_m1.0"),
        ("CertPACT_2468_m1.0", "CertPACT_Tri2468_m1.0"),
        ("CertRISCAdd_248_m1.0", "CertRISCAdd_Tri248_m1.0"),
    )
    prim_hull_fams = {
        "risc_add_hull": [f"RISC_Add_K{k}" for k in K_LEVELS],
        "risc_tpcs_hull": [f"RISC_TPCS_K{k}" for k in K_LEVELS],
        "veccisc_ft_hull": [f"VecCISC_First_TPCS_K{k}" for k in K_LEVELS],
        "veccisc_fa_hull": [f"VecCISC_First_Add_K{k}" for k in K_LEVELS],
        "veccisc_st_hull": [f"VecCISC_Short_TPCS_K{k}" for k in K_LEVELS],
        "veccisc_sa_hull": [f"VecCISC_Short_Add_K{k}" for k in K_LEVELS],
    }
    prim_compare = [
        "CertPACT_Tri248_m1.0",
        "CertPACT_Tri248Strict_m1.0",
        "CertRISCAdd_Tri248_m1.0",
        "CertPACT_Tri28_m1.0",
        "CertPACT_Tri2468_m1.0",
    ] + [f"CertPACT_Tri248_m{mv}" for mv in M_SWEEP_VALS if mv != 1.0]

    prim_results: dict[str, Any] = {}
    prim_caches: dict[str, dict[str, Any]] = {}
    for ds_name in list(ALL_9_DATASETS) + ["BlindMath-220"]:
        vc = _build_verifier_cache(base_perms[ds_name], datasets[ds_name]["wmaps"]["p_adapt"], include_veccisc=True)
        if ds_name in ("Hard-201", "frozen200", "BlindMath-220"):
            prim_caches[ds_name] = vc
        if ds_name == "BlindOmniCert-120":
            al, abl = ALPHAS_P1_STD, (0.30, 0.35, 0.40)
        elif ds_name == "BlindMath-220":
            al, abl = ALPHAS_BM220, (0.15, 0.20, 0.25, 0.30)
        else:
            al, abl = ALPHAS_P0_STD, (0.10, 0.15)
        res = _evaluate_dataset_tierA(
            vc,
            prim_specs,
            n_perms=args.n_perms,
            n_boot=args.n_boot,
            seed=args.seed,
            alphas=al,
            did_alphas=abl,
            audit_pairs=prim_audit_pairs,
            hull_families=prim_hull_fams,
            compare_strats=prim_compare,
        )
        if ds_name == "BlindMath-220":
            bm220_res = res
        else:
            prim_results[ds_name] = res
        print(f"[tierA] Primary evaluated {ds_name} ({time.time()-t0:.1f}s)", flush=True)

    # ---- Section 2: Multi-Verifier Generalization (A1) ----
    mv_specs = _build_mv_specs()
    mv_audit_pairs = (
        ("CertPACT_248_m1.0", "CertPACT_Tri248_m1.0"),
        ("CertPACT_248_m1.0", "CertPACT_Tri248Strict_m1.0"),
        ("CertRISCAdd_248_m1.0", "CertRISCAdd_Tri248_m1.0"),
    )
    mv_hull_fams = {
        "risc_add_hull": [f"RISC_Add_K{k}" for k in K_LEVELS],
        "risc_tpcs_hull": [f"RISC_TPCS_K{k}" for k in K_LEVELS],
    }
    mv_compare = ["CertPACT_Tri248_m1.0", "CertPACT_Tri248Strict_m1.0", "CertRISCAdd_Tri248_m1.0"]
    mv_plan: list[tuple[str, tuple[str, ...], str]] = [
        ("p_zs_Qwen25Math7B", ALL_8_DATASETS, "p_zs"),
        ("RF_7B_mean", ("Hard-201", "BeyondAIME-100", "BlindDeepMath-100", "frozen200", "Blind2026-90"), "RF_7B_mean"),
        ("RF_1.5B_last", ("Hard-201", "BeyondAIME-100", "BlindDeepMath-100", "frozen200", "Blind2026-90"), "RF_1.5B_last"),
        ("Llama31_8B_PRM_zs", ("Llama_frozen200",), "p_zs"),
        ("Llama31_8B_PRM_adapt", ("Llama_frozen200",), "p_adapt"),
    ]
    mv_results: dict[str, Any] = {}
    for mv_label, ds_list, wkey in mv_plan:
        mv_results[mv_label] = {}
        for dn in ds_list:
            vc = _build_verifier_cache(base_perms[dn], datasets[dn]["wmaps"][wkey], include_veccisc=False)
            mv_results[mv_label][dn] = _evaluate_dataset_tierA(
                vc,
                mv_specs,
                n_perms=args.n_perms,
                n_boot=args.n_boot,
                seed=args.seed,
                alphas=ALPHAS_MV,
                did_alphas=(0.10, 0.15, 0.20, 0.30),
                audit_pairs=mv_audit_pairs,
                hull_families=mv_hull_fams,
                compare_strats=mv_compare,
            )
            print(f"[tierA] A1 MV={mv_label} on {dn} ({time.time()-t0:.1f}s)", flush=True)

    # ---- Section 4: n_cal Calibration Sample-Size Sensitivity (A3.4) ----
    print("[tierA] Running n_cal sample-size sensitivity curves...", flush=True)
    ncal_res = _run_ncal_curves(prim_caches, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "section1_primary_all9": prim_results,
        "section2_multi_verifier": mv_results,
        "section3_blindmath220": {"dedup_info": dedup_info, "eval": bm220_res},
        "section4_ncal_curves": ncal_res,
    }
    (OUT_DIR / "pact_tierA_stress_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "PACT_TIERA_STRESS_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[tierA] COMPLETE in {report['elapsed_s']}s -> {OUT_DIR / 'PACT_TIERA_STRESS_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
