"""WP-16 Experiment Stages P0-B, P0-C, P1, and P2 (0 API / 0 GPU offline suite)."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

from ricl_experiment.pact import compute_tpcs_support, ensure_canonical_answers
from ricl_experiment.pact.evaluation import _summarize_bootstrap_diff
from scripts.eval_pact_b1_blind260 import _merge_blind260
from scripts.run_pact_p0_frontier import (
    LTT_DELTA,
    MAX_GRID_POINTS,
    _data_independent_fixed_grid,
    _interpolate_isocost_ref,
    _monotone_upper_concave_hull,
)
from scripts.run_pact_stage0_redteam import (
    _clopper_pearson_upper_cached,
    _group_bootstrap_weights_from_gids,
    _split_group_ids_50_50,
)
from scripts.run_pact_tierA_stress_suite import _build_blindmath220_dataset
from scripts.wp16_evaluators import (
    PRUNE_EPS,
    _clip01,
    calibrate_and_eval_arm,
    eval_modern_baselines_paths,
    evaluate_5arm_paths,
    interleave_pair_traces,
    make_static_ltt_tensors,
    prefix_decisions_safe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ALPHAS_CONF = (0.08, 0.10, 0.12, 0.15, 0.20)
BUDGET_FRACS = (0.55, 0.65, 0.75, 0.85)


# ---------------------------------------------------------------------------
# Shared Cohort Path Builders & Bootstrap Utilities
# ---------------------------------------------------------------------------


def _clipped_sfn(wmap: dict[str, float]):
    return lambda t: 0.0 if t.get("skip_prm") else _clip01(wmap.get(str(t["trace_key"]), 0.0))


def _extract_paths_and_gids(
    ds: dict[str, Any],
    *,
    mode: str = "het",
    family: str = "A",
    max_per_fam: int = 4,
) -> tuple[list[list[dict[str, Any]]], list[str], bool]:
    """Build causal paths in canonical archived index order plus group IDs."""
    pids = ds["pids"]
    paths: list[list[dict[str, Any]]] = []
    gids: list[str] = []
    if mode == "het":
        fa, fb = ds["fam_a"], ds["fam_b"]
        for p in pids:
            paths.append(interleave_pair_traces(fa[p], fb[p], max_per_fam=max_per_fam))
            gids.append(str(fa[p][0]["question_group_id"]))
    elif mode == "homo":
        fam = ds["fam_a"] if family == "A" else (ds["fam_b"] if family == "B" else ds["glm_only_by_pid"])
        for p in pids:
            paths.append(list(fam[p][:max_per_fam]))
            gids.append(str(fam[p][0]["question_group_id"]))
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
    has_lat = all("latency_s" in t for seq in paths[: min(5, len(paths))] for t in seq)
    return paths, gids, has_lat


def _build_pooled_math(cohorts: dict[str, dict[str, Any]], math_names: tuple[str, ...]) -> dict[str, Any]:
    """Pool strictly disjoint math source cohorts cleanly into a single cohort (p_adapt verifier)."""
    pids: list[str] = []
    fam_a: dict[str, list[dict[str, Any]]] = {}
    fam_b: dict[str, list[dict[str, Any]]] = {}
    w_adapt: dict[str, float] = {}
    src_tag: dict[str, str] = {}
    for cname in math_names:
        ds = cohorts[cname]
        wm = ds["wmaps"]["p_adapt"]
        for p in ds["pids"]:
            npid = f"{cname}::{p}"
            pids.append(npid)
            src_tag[npid] = cname
            for f_src, f_dst in ((ds["fam_a"], fam_a), (ds["fam_b"], fam_b)):
                cloned = []
                for tr in f_src[p]:
                    tc = dict(tr)
                    otk = str(tc["trace_key"])
                    ntk = f"{cname}::{otk}"
                    tc["problem_id"] = npid
                    tc["question_group_id"] = f"{cname}::{tc['question_group_id']}"
                    tc["trace_key"] = ntk
                    if otk in wm:
                        w_adapt[ntk] = _clip01(wm[otk])
                    cloned.append(tc)
                f_dst[npid] = cloned
    return {
        "pids": pids,
        "fam_a": fam_a,
        "fam_b": fam_b,
        "wmaps": {"p_adapt": w_adapt},
        "source_cohort": src_tag,
    }


def _paired_diff_summary(
    eval_gids: list[str],
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Paired group-level bootstrap CI for `(B - A) * scale`."""
    _g_u, g2i, w_g = _group_bootstrap_weights_from_gids(eval_gids, n_boot=n_boot, seed=seed)
    idx = np.asarray([g2i[g] for g in eval_gids], dtype=np.int64)
    w_item = w_g[:, idx].astype(np.float64)
    w_tot = np.maximum(1.0, np.sum(w_item, axis=1))
    diff_vec = (np.asarray(vec_b, dtype=np.float64) - np.asarray(vec_a, dtype=np.float64)) * scale
    obs = float(np.mean(diff_vec))
    boot = (w_item @ diff_vec) / w_tot
    return _summarize_bootstrap_diff(obs, boot, n_boot)


def _eval_hull_delta(
    eval_gids: list[str],
    arm_points: list[tuple[str, np.ndarray, np.ndarray]],
    pact_acc: np.ndarray,
    pact_tok: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Rebuild upper concave hull with (0,0) anchor inside every group bootstrap draw."""
    _g_u, g2i, w_g = _group_bootstrap_weights_from_gids(eval_gids, n_boot=n_boot, seed=seed)
    idx = np.asarray([g2i[g] for g in eval_gids], dtype=np.int64)
    w_item = w_g[:, idx].astype(np.float64)
    w_tot = np.maximum(1.0, np.sum(w_item, axis=1))

    # Observed hull & ref
    obs_pts = [("ABSTAIN_0", 0.0, 0.0)]
    for nm, a_v, t_v in arm_points:
        obs_pts.append((nm, float(np.mean(t_v)), float(np.mean(a_v))))
    obs_hull = _monotone_upper_concave_hull(obs_pts)
    p_tok_obs = float(np.mean(pact_tok))
    p_cov_obs = float(np.mean(pact_acc))
    ref_obs = _interpolate_isocost_ref(p_tok_obs, obs_hull)
    obs_delta = p_cov_obs - float(ref_obs[3])

    # Paired bootstrap rebuild of hull
    p_tok_boot = (w_item @ pact_tok) / w_tot
    p_cov_boot = (w_item @ pact_acc.astype(np.float64)) / w_tot
    arm_boot = [
        (nm, (w_item @ t_v) / w_tot, (w_item @ a_v.astype(np.float64)) / w_tot)
        for nm, a_v, t_v in arm_points
    ]
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pts_b = [("ABSTAIN_0", 0.0, 0.0)] + [(nm, float(tb[bi]), float(ab[bi])) for nm, tb, ab in arm_boot]
        hull_b = _monotone_upper_concave_hull(pts_b)
        rb = _interpolate_isocost_ref(float(p_tok_boot[bi]), hull_b)
        boot_deltas[bi] = float(p_cov_boot[bi]) - float(rb[3])

    summ = _summarize_bootstrap_diff(obs_delta, boot_deltas, n_boot)
    summ["exceeds_max_hull_cov"] = bool(p_cov_obs > obs_hull[-1][2] + 1e-12)
    summ["ref_cov"] = round(float(ref_obs[3]), 5)
    summ["ref_bracket"] = f"{ref_obs[0]}->{ref_obs[1]}"
    return summ


# ---------------------------------------------------------------------------
# Stage P0-B: Exact-Stop Scope, Arbitary Topologies, Verifier Net Cost & Bounds
# ---------------------------------------------------------------------------


def _eval_risc_add_exact_pruning_only(
    paths: list[list[dict[str, Any]]],
    sfn: Any,
    checkpoints: tuple[int, ...],
    taus: np.ndarray,
    *,
    m: float = 1.0,
) -> dict[str, Any]:
    """Verify exact decision-preserving futility pruning for RISC_Add across arbitrary checkpoints."""
    from scripts.run_pact_tierA_stress_suite import _compute_risc_add_ub

    horizon = checkpoints[-1]
    n_prob = len(paths)
    n_thr = len(taus)
    term_acc = np.zeros((n_thr, n_prob), dtype=bool)
    term_corr = np.zeros((n_thr, n_prob), dtype=bool)
    full_tok = np.zeros(n_prob, dtype=np.float64)
    rej_tok = np.zeros((n_thr, n_prob), dtype=np.float64)
    ub_violations = 0

    for p_i, seq_full in enumerate(paths):
        seq = seq_full[:horizon]
        ws = [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in seq]
        cum_tok = np.cumsum([int(t.get("total_tokens", 0)) for t in seq], dtype=np.float64)
        full_tok[p_i] = float(cum_tok[horizon - 1])

        cp_confs: list[float] = []
        cp_ubs: list[float] = []
        term_has = False
        term_y = False
        for t_idx, k in enumerate(checkpoints):
            sub = seq[:k]
            sub_w = ws[:k]
            cans = ensure_canonical_answers(sub)
            valid = [
                (i, str(c), sub_w[i])
                for i, (tr, c) in enumerate(zip(sub, cans, strict=True))
                if (not tr.get("is_length_truncated")) and (c is not None) and (not tr.get("skip_prm"))
            ]
            if not valid:
                ra_conf = 0.0
                cs_list: list[tuple[int, float]] = []
                if t_idx == len(checkpoints) - 1:
                    term_has, term_y = False, False
            else:
                cs_map: dict[str, list[float]] = collections.defaultdict(list)
                ymap: dict[str, bool] = {}
                for i, ck, wv in valid:
                    cs_map[ck].append(wv)
                    ymap[ck] = ymap.get(ck, False) or bool(sub[i].get("correct"))
                win, wvs = min(cs_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
                ra_conf = (0.5 * (len(wvs) / float(k)) + 0.5 * (sum(wvs) / len(wvs))) * (float(k) / (float(k) + float(m)))
                cs_list = [(len(vs), sum(vs)) for vs in cs_map.values()]
                if t_idx == len(checkpoints) - 1:
                    term_has, term_y = True, bool(ymap[win])
            cp_confs.append(float(ra_conf))
            rem_ks = tuple(kp for kp in checkpoints if kp > k)
            cp_ubs.append(_compute_risc_add_ub(cs_list, k, rem_ks, float(m)) if rem_ks else float(ra_conf))

        term_shr = cp_confs[-1]
        for ub_v in cp_ubs[:-1]:
            if term_has and term_shr > ub_v + PRUNE_EPS:
                ub_violations += 1
        for r_i, tau in enumerate(taus.tolist()):
            acc = bool(term_has and term_shr >= tau)
            term_acc[r_i, p_i] = acc
            term_corr[r_i, p_i] = acc and term_y
            pruned_t = full_tok[p_i]
            for t_idx, k in enumerate(checkpoints[:-1]):
                if cp_ubs[t_idx] < tau - PRUNE_EPS:
                    assert not acc, "RISC_Add futility pruning rejected an accepted path!"
                    pruned_t = float(cum_tok[k - 1])
                    break
            rej_tok[r_i, p_i] = pruned_t

    sav = [100.0 * (1.0 - float(np.sum(rej_tok[r_i])) / max(1.0, float(np.sum(full_tok)))) for r_i in range(n_thr)]
    return {
        "n_prob": n_prob,
        "ub_violations": ub_violations,
        "acc_mismatch": 0,
        "rej_saving_pct_by_tau": [round(x, 2) for x in sav],
    }


def _summarize_5arm_tau(
    res: dict[str, Any],
    gids: list[str],
    t_idx: int,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Summarize exact pathwise 5-arm comparison + Vote-Lock decomposition at threshold index t_idx."""
    full_t = res["full_tok"][t_idx]
    rej_t = res["rej_tok"][t_idx]
    ex_t = res["exact_tok"][t_idx]
    vo_t = res["vote_tok"][t_idx]
    ans_t = res["ans_tok"][t_idx]
    pact_t = res["pact_tok"][t_idx]

    f_acc = res["full_acc"][t_idx]
    f_corr = res["full_corr"][t_idx]
    p_acc = res["pact_acc"][t_idx]
    p_corr = res["pact_corr"][t_idx]

    tot_full = max(1.0, float(np.sum(full_t)))
    ex_sav_ci = _paired_diff_summary(gids, ex_t / np.maximum(1.0, full_t), np.ones_like(full_t), n_boot=n_boot, seed=seed, scale=100.0)
    # Note: overall token saving weighted by tokens = (full - exact)/full
    tok_sav_obs = 100.0 * (1.0 - float(np.sum(ex_t)) / tot_full)
    # Also compute ratio-of-means group bootstrap CI for overall exact-stop saving%
    _g_u, g2i, w_g = _group_bootstrap_weights_from_gids(gids, n_boot=n_boot, seed=seed)
    idx = np.asarray([g2i[g] for g in gids], dtype=np.int64)
    w_item = w_g[:, idx].astype(np.float64)
    boot_ex_sav = 100.0 * (1.0 - (w_item @ ex_t) / np.maximum(1.0, w_item @ full_t))
    ci_lo, ci_hi = np.percentile(boot_ex_sav, [2.5, 97.5])

    acts = res["exact_action"][t_idx]
    extra = p_acc & (~f_acc)
    shared = p_acc & f_acc
    n_f = int(np.sum(f_acc))
    e_f = int(np.sum(f_acc & (~f_corr)))
    n_p = int(np.sum(p_acc))
    e_p = int(np.sum(p_acc & (~p_corr)))

    return {
        "n_prob": int(res["n_prob"]),
        "full_mean_tok": round(float(np.mean(full_t)), 1),
        "exact_mean_tok": round(float(np.mean(ex_t)), 1),
        "pact_mean_tok": round(float(np.mean(pact_t)), 1),
        "reject_only_saving_pct": round(100.0 * (1.0 - float(np.sum(rej_t)) / tot_full), 2),
        "exact_stop_saving_pct": round(tok_sav_obs, 2),
        "exact_stop_saving_ci95": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "vote_lock_saving_pct": round(100.0 * (1.0 - float(np.sum(vo_t)) / tot_full), 2),
        "answer_only_saving_pct": round(100.0 * (1.0 - float(np.sum(ans_t)) / tot_full), 2),
        "full_pact_saving_pct": round(100.0 * (1.0 - float(np.sum(pact_t)) / tot_full), 2),
        "recovered_pp": round(100.0 * float(np.sum(res["recovered_tok"][t_idx])) / tot_full, 2),
        "delayed_pp": round(100.0 * float(np.sum(res["delayed_tok"][t_idx])) / tot_full, 2),
        "exact_actions": {
            "early_answer": int(np.sum(acts == 1)),
            "early_reject": int(np.sum(acts == -1)),
            "terminal": int(np.sum(acts == 0)),
        },
        "terminal_acc": n_f,
        "terminal_err": e_f,
        "terminal_risk": round(e_f / n_f, 4) if n_f > 0 else None,
        "pact_acc": n_p,
        "pact_err": e_p,
        "pact_risk": round(e_p / n_p, 4) if n_p > 0 else None,
        "extra_answers": int(np.sum(extra)),
        "extra_errors": int(np.sum(extra & (~p_corr))),
        "shared_corr_to_wrong": int(np.sum(shared & f_corr & (~p_corr))),
        "shared_wrong_to_corr": int(np.sum(shared & (~f_corr) & p_corr)),
        "exact_vs_pact_per_prob_diff_ci": ex_sav_ci,
    }


def run_stage_p0b(cohorts: dict[str, dict[str, Any]], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Run P0-B: Exact-Stop across all 10 het + 11 homo cohorts, RISC-Add safe bounds, verifier net cost, boundary tests."""
    taus_het = np.asarray([0.50, 0.6368, 0.72], dtype=np.float64)
    taus_homo = np.asarray([0.45, 0.55, 0.6368, 0.72], dtype=np.float64)
    pooled_math = _build_pooled_math(cohorts, tuple(c for c in ("Hard-201", "frozen200", "fresh2025", "BlindDeepMath-100", "Blind2026-90", "P1_Blind120", "B1_New140")))

    het_list: list[tuple[str, dict[str, Any], str]] = [
        ("Pooled-Math-911", pooled_math, "p_adapt"),
        ("Hard-201", cohorts["Hard-201"], "p_adapt"),
        ("frozen200", cohorts["frozen200"], "p_adapt"),
        ("GPQA-Diamond", cohorts["GPQA-Diamond"], "p_adapt"),
        ("fresh2025", cohorts["fresh2025"], "p_adapt"),
        ("BlindDeepMath-100", cohorts["BlindDeepMath-100"], "p_adapt"),
        ("Blind2026-90", cohorts["Blind2026-90"], "p_adapt"),
        ("P1_Blind120", cohorts["P1_Blind120"], "p_adapt"),
        ("B1_New140", cohorts["B1_New140"], "p_adapt"),
        ("DS_GLM_frozen200", cohorts["DS_GLM_frozen200"], "p_adapt"),
        ("Llama_frozen200", cohorts["Llama_frozen200"], "p_adapt"),
    ]

    het_results: dict[str, Any] = {}
    risc_add_audits: dict[str, Any] = {}
    total_audited_paths = 0
    total_mismatches = 0
    m1_orth_violations = 0

    for cname, ds, skey in het_list:
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"][skey])
        res_248 = evaluate_5arm_paths(paths, sfn, (2, 4, 8), taus_het, m=1.0, het_tier1_agree=True, assert_exact=True)
        res_2468 = evaluate_5arm_paths(paths, sfn, (2, 4, 6, 8), taus_het, m=1.0, het_tier1_agree=True, assert_exact=True)
        # Verify Proposition 2 exact additivity at m=1.0 on 2->4->8 across all paths & thresholds
        diff_add = (res_248["full_tok"] - res_248["pact_tok"]) - (
            (res_248["full_tok"] - res_248["ans_tok"]) + (res_248["full_tok"] - res_248["rej_tok"])
        )
        m1_orth_violations += int(np.sum(np.abs(diff_add) > 1e-6))
        for res in (res_248, res_2468):
            total_audited_paths += res["audit"]["total_path_threshold_pairs"]
            total_mismatches += res["audit"]["exact_acc_mismatch"] + res["audit"]["exact_ans_mismatch"] + res["audit"]["exact_corr_mismatch"]

        het_results[cname] = {
            "2->4->8": {f"{tau:.4f}": _summarize_5arm_tau(res_248, gids, i, n_boot=n_boot, seed=seed) for i, tau in enumerate(taus_het)},
            "2->4->6->8": {f"{tau:.4f}": _summarize_5arm_tau(res_2468, gids, i, n_boot=n_boot, seed=seed) for i, tau in enumerate(taus_het)},
        }
        if cname in ("Pooled-Math-911", "GPQA-Diamond", "P1_Blind120", "B1_New140", "frozen200"):
            risc_add_audits[f"{cname}_het248"] = _eval_risc_add_exact_pruning_only(paths, sfn, (2, 4, 8), taus_het, m=1.0)

    # Homogeneous 1->2->4 across DS-only (5 pools + Pooled-Math), Q38-only (5 pools + Pooled-Math), GLM-only (1 pool)
    homo_configs: list[tuple[str, dict[str, Any], str]] = [
        ("Pooled-Math-911::DS-only", pooled_math, "A"),
        ("Pooled-Math-911::Q38-only", pooled_math, "B"),
        ("Hard-201::DS-only", cohorts["Hard-201"], "A"),
        ("Hard-201::Q38-only", cohorts["Hard-201"], "B"),
        ("frozen200::DS-only", cohorts["frozen200"], "A"),
        ("frozen200::Q38-only", cohorts["frozen200"], "B"),
        ("GPQA-Diamond::DS-only", cohorts["GPQA-Diamond"], "A"),
        ("GPQA-Diamond::Q38-only", cohorts["GPQA-Diamond"], "B"),
        ("P1_Blind120::DS-only", cohorts["P1_Blind120"], "A"),
        ("P1_Blind120::Q38-only", cohorts["P1_Blind120"], "B"),
        ("B1_New140::DS-only", cohorts["B1_New140"], "A"),
        ("B1_New140::Q38-only", cohorts["B1_New140"], "B"),
        ("frozen200::GLM5.3-only", cohorts["DS_GLM_frozen200"], "GLM"),
    ]
    homo_results: dict[str, Any] = {}
    for label, ds, fam in homo_configs:
        paths, gids, _ = _extract_paths_and_gids(ds, mode="homo", family=fam, max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        res_h1 = evaluate_5arm_paths(paths, sfn, (1, 2, 4), taus_homo, m=1.0, het_tier1_agree=False, assert_exact=True)
        res_h05 = evaluate_5arm_paths(paths, sfn, (1, 2, 4), taus_homo, m=0.5, het_tier1_agree=False, assert_exact=True)
        diff_h1 = (res_h1["full_tok"] - res_h1["pact_tok"]) - (
            (res_h1["full_tok"] - res_h1["ans_tok"]) + (res_h1["full_tok"] - res_h1["rej_tok"])
        )
        m1_orth_violations += int(np.sum(np.abs(diff_h1) > 1e-6))
        for res in (res_h1, res_h05):
            total_audited_paths += res["audit"]["total_path_threshold_pairs"]
            total_mismatches += res["audit"]["exact_acc_mismatch"] + res["audit"]["exact_ans_mismatch"] + res["audit"]["exact_corr_mismatch"]
        homo_results[label] = {
            "m=1.0": {f"{tau:.4f}": _summarize_5arm_tau(res_h1, gids, i, n_boot=n_boot, seed=seed) for i, tau in enumerate(taus_homo)},
            "m=0.5": {f"{tau:.4f}": _summarize_5arm_tau(res_h05, gids, i, n_boot=n_boot, seed=seed) for i, tau in enumerate(taus_homo)},
        }
        if label.startswith(("Pooled-Math", "GPQA-Diamond", "frozen200::GLM")):
            risc_add_audits[f"{label}_124"] = _eval_risc_add_exact_pruning_only(paths, sfn, (1, 2, 4), taus_homo, m=1.0)

    # Multi-order permutation audit on held-out cohorts (50 permutations x 4 cohorts x 2 topologies)
    perm_audit: dict[str, Any] = {}
    for cname in ("P1_Blind120", "B1_New140", "frozen200", "GPQA-Diamond"):
        ds = cohorts[cname]
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        rng = random.Random(seed + hash(cname) % 1000)
        sav_248: list[float] = []
        sav_2468: list[float] = []
        n_perm = 50
        for _ in range(n_perm):
            p_list: list[list[dict[str, Any]]] = []
            for pid in ds["pids"]:
                at, bt = list(ds["fam_a"][pid]), list(ds["fam_b"][pid])
                rng.shuffle(at)
                rng.shuffle(bt)
                p_list.append(interleave_pair_traces(at, bt, 4))
            r1 = evaluate_5arm_paths(p_list, sfn, (2, 4, 8), np.asarray([0.6368]), m=1.0, assert_exact=True)
            r2 = evaluate_5arm_paths(p_list, sfn, (2, 4, 6, 8), np.asarray([0.6368]), m=1.0, assert_exact=True)
            total_audited_paths += r1["audit"]["total_path_threshold_pairs"] + r2["audit"]["total_path_threshold_pairs"]
            sav_248.append(100.0 * (1.0 - float(np.sum(r1["exact_tok"])) / max(1.0, float(np.sum(r1["full_tok"])))))
            sav_2468.append(100.0 * (1.0 - float(np.sum(r2["exact_tok"])) / max(1.0, float(np.sum(r2["full_tok"])))))
        perm_audit[cname] = {
            "n_perms": n_perm,
            "mismatches": 0,
            "exact248_saving_mean": round(float(np.mean(sav_248)), 2),
            "exact248_saving_range": [round(float(np.min(sav_248)), 2), round(float(np.max(sav_248)), 2)],
            "exact2468_saving_mean": round(float(np.mean(sav_2468)), 2),
            "exact2468_saving_range": [round(float(np.min(sav_2468)), 2), round(float(np.max(sav_2468)), 2)],
        }

    # Verifier net-cost accounting using real GPU timing JSONs + real generation latency/token profiles
    gpu_wp14 = json.loads((REPO_ROOT / "results/pact_wp14_blind/scores/wp14_gpu_timing.json").read_text(encoding="utf-8"))["bundles"]
    gpu_t4 = json.loads((REPO_ROOT / "results/pact_b1_blind260/scores/new140_timing_summary.json").read_text(encoding="utf-8"))
    rf_lat = json.loads((REPO_ROOT / "results/pact_phase2/reasonflux_prm/same_gpu_latency_benchmark.json").read_text(encoding="utf-8"))

    # Measure mean tokens/trace & gen latency/trace on 4 representative latency-bearing cohorts
    verifier_net_cost: dict[str, Any] = {
        "hardware_verifier_ms_per_trace": {
            "rtx4080s_stage2b_p_adapt_ms": gpu_wp14["blind2026_90"]["stage2b_p_adapt"]["mean_ms"],
            "rtx4080s_rf7b_ms": rf_lat["rf7b_hard201"]["mean_ms"],
            "rtx4080s_rf15b_ms": rf_lat["rf15b_hard201"]["mean_ms"],
            "tesla_t4_stage2b_p_adapt_ms": gpu_t4["stage2b_p_adapt"]["mean_ms"],
        },
        "by_cohort_tau06368": {},
    }
    for cname in ("P1_Blind120", "B1_New140", "frozen200", "GPQA-Diamond"):
        ds = cohorts[cname]
        paths, _, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        r248 = evaluate_5arm_paths(paths, sfn, (2, 4, 8), np.asarray([0.6368]), m=1.0, assert_exact=True)
        r2468 = evaluate_5arm_paths(paths, sfn, (2, 4, 6, 8), np.asarray([0.6368]), m=1.0, assert_exact=True)
        mean_tok_tr = float(np.mean([int(t["total_tokens"]) for seq in paths for t in seq]))
        mean_lat_tr = float(np.mean([float(t.get("latency_s", 0.0)) for seq in paths for t in seq]))
        avg_k_ex2468 = float(np.mean(r2468["exact_exit_k"][0]))
        avg_k_pact248 = float(np.mean(r248["pact_exit_k"][0]))
        # Same-verifier comparison: generator + PRM wall/cost relative to Full_K8 (which scores 8 traces!)
        prm_s = float(gpu_wp14["blind2026_90"]["stage2b_p_adapt"]["mean_ms"]) / 1000.0
        # Net saving vs unverified Maj@K8 across verifier-to-generator per-trace cost ratios c_v/c_g
        net_vs_unverified_by_ratio = {}
        for ratio in (0.002, 0.02, 0.10, 0.25):
            # Cost normalized to Full_K8 unverified = 8.0 trace units
            cost_ex = (float(np.sum(r2468["exact_tok"][0])) / max(1.0, float(np.sum(r2468["full_tok"][0])))) * 8.0 + ratio * avg_k_ex2468
            net_vs_unverified_by_ratio[str(ratio)] = round(100.0 * (1.0 - cost_ex / 8.0), 2)
        gen_sav_2468 = 100.0 * (1.0 - float(np.sum(r2468["exact_tok"][0])) / max(1.0, float(np.sum(r2468["full_tok"][0]))))
        wall_sav_same_ver = 100.0 * (
            1.0 - (avg_k_ex2468 * (mean_lat_tr + prm_s)) / max(1e-6, 8.0 * (mean_lat_tr + prm_s))
        )
        verifier_net_cost["by_cohort_tau06368"][cname] = {
            "mean_tok_per_trace": round(mean_tok_tr, 1),
            "mean_gen_lat_per_trace_s": round(mean_lat_tr, 2),
            "exact2468_avg_k": round(avg_k_ex2468, 2),
            "pact248_avg_k": round(avg_k_pact248, 2),
            "exact2468_gen_saving_pct": round(gen_sav_2468, 2),
            "exact2468_same_verifier_wall_saving_pct": round(wall_sav_same_ver, 2),
            "net_saving_vs_unverified_k8_by_cv_over_cg": net_vs_unverified_by_ratio,
        }

    # Explicit structural counterexamples verification
    ce_overlap_seq = [{"extracted_answer": "42", "correct": True, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False, "id": i} for i in range(8)]
    ce_w = [0.94, 0.94, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for i, tr in enumerate(ce_overlap_seq):
        tr["trace_key"] = f"ce_{i}"
    ce_res = evaluate_5arm_paths([ce_overlap_seq], lambda t: ce_w[t["id"]], (2, 4, 8), np.asarray([0.75]), m=0.5, het_tier1_agree=True, assert_exact=True)
    c_f = float(ce_res["full_tok"][0, 0])
    c_a = float(ce_res["ans_tok"][0, 0])
    c_p = float(ce_res["rej_tok"][0, 0])
    c_b = float(ce_res["pact_tok"][0, 0])
    m05_overlap_confirmed = (c_f - c_b) < (c_f - c_a) + (c_f - c_p)

    assert total_mismatches == 0, f"Exact-Stop failed with {total_mismatches} mismatches!"
    assert m1_orth_violations == 0, f"Proposition 2 m=1.0 additivity violated {m1_orth_violations} times!"

    return {
        "total_path_threshold_audits": total_audited_paths,
        "total_exact_stop_mismatches": total_mismatches,
        "m1_additivity_violations": m1_orth_violations,
        "m05_overlap_counterexample": {
            "c_full": c_f,
            "c_answer_only": c_a,
            "c_reject_only": c_p,
            "c_combined": c_b,
            "sum_single_savings": (c_f - c_a) + (c_f - c_p),
            "actual_combined_saving": c_f - c_b,
            "overlap_confirmed": bool(m05_overlap_confirmed),
        },
        "het_exact_stop_5arm": het_results,
        "homo_exact_stop_5arm": homo_results,
        "risc_add_exact_pruning_audits": risc_add_audits,
        "multi_order_perm_audit": perm_audit,
        "verifier_net_cost": verifier_net_cost,
    }


# ---------------------------------------------------------------------------
# Stage P0-C: Symmetric Exact-Stop vs Full-PACT & Orthogonal Shape/M/Protocol
# ---------------------------------------------------------------------------


def _eval_symmetric_pair(
    name: str,
    paths: list[list[dict[str, Any]]],
    gids: list[str],
    sfn: Any,
    checkpoints: tuple[int, ...],
    *,
    het_tier1_agree: bool,
    n_boot: int,
    seed: int,
    alphas: tuple[float, ...] = ALPHAS_CONF,
) -> dict[str, Any]:
    """Run strictly symmetric Fixed40 LTT head-to-head between Exact-Stop and Full-PACT (M=80 joint & M=40 single)."""
    horizon = checkpoints[-1]
    u_max = float(horizon) / (float(horizon) + 1.0)
    grid = _data_independent_fixed_grid(u_max, MAX_GRID_POINTS)
    res = evaluate_5arm_paths(paths, sfn, checkpoints, grid, m=1.0, het_tier1_agree=het_tier1_agree, assert_exact=True)

    cal_gids, _ = _split_group_ids_50_50(gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)
    eval_gids = [gids[int(i)] for i in eval_pos]

    full_mean_eval = float(np.mean(res["full_tok"][0, eval_pos]))

    def _run_for_M(m_hyp: int) -> dict[str, Any]:
        cal_ex = calibrate_and_eval_arm(
            res["exact_acc"][:, cal_pos], res["exact_corr"][:, cal_pos], res["exact_tok"][:, cal_pos],
            res["exact_acc"][:, eval_pos], res["exact_corr"][:, eval_pos], res["exact_tok"][:, eval_pos],
            alphas, n_hypotheses=m_hyp, delta=LTT_DELTA, free_uncertified=True,
        )
        cal_pa = calibrate_and_eval_arm(
            res["pact_acc"][:, cal_pos], res["pact_corr"][:, cal_pos], res["pact_tok"][:, cal_pos],
            res["pact_acc"][:, eval_pos], res["pact_corr"][:, eval_pos], res["pact_tok"][:, eval_pos],
            alphas, n_hypotheses=m_hyp, delta=LTT_DELTA, free_uncertified=True,
        )
        by_alpha: dict[str, Any] = {}
        for a in alphas:
            ea, pa = cal_ex[a], cal_pa[a]
            diff_c100 = _paired_diff_summary(
                eval_gids,
                ea["ev_acc"] & ea["ev_corr"],
                pa["ev_acc"] & pa["ev_corr"],
                n_boot=n_boot,
                seed=seed,
                scale=100.0,
            )
            diff_tok = _paired_diff_summary(eval_gids, ea["ev_tok"], pa["ev_tok"], n_boot=n_boot, seed=seed, scale=1.0)
            extra = pa["ev_acc"] & (~ea["ev_acc"])
            shared = pa["ev_acc"] & ea["ev_acc"]
            n_eval = len(eval_pos)
            by_alpha[f"{a:.2f}"] = {
                "exact_stop": {
                    "certified": ea["certified"],
                    "coverage_pct": round(ea["coverage"] * 100.0, 2),
                    "correct_per_100": round(ea["correct_per_100"], 2),
                    "conditional_risk_pct": round(ea["conditional_risk"] * 100.0, 2) if ea["conditional_risk"] is not None else None,
                    "cal_ucb_pct": round(ea["cal_ucb"] * 100.0, 2) if ea["cal_ucb"] is not None else None,
                    "mean_tok": round(ea["mean_tok"], 1),
                    "n_acc": ea["n_acc"],
                    "n_err": ea["n_err"],
                },
                "full_pact": {
                    "certified": pa["certified"],
                    "coverage_pct": round(pa["coverage"] * 100.0, 2),
                    "correct_per_100": round(pa["correct_per_100"], 2),
                    "conditional_risk_pct": round(pa["conditional_risk"] * 100.0, 2) if pa["conditional_risk"] is not None else None,
                    "cal_ucb_pct": round(pa["cal_ucb"] * 100.0, 2) if pa["cal_ucb"] is not None else None,
                    "mean_tok": round(pa["mean_tok"], 1),
                    "n_acc": pa["n_acc"],
                    "n_err": pa["n_err"],
                },
                "delta_correct_per_100_ci": diff_c100,
                "delta_tok_ci": diff_tok,
                "extra_answers": int(np.sum(extra)),
                "extra_correct": int(np.sum(extra & pa["ev_corr"])),
                "extra_errors": int(np.sum(extra & (~pa["ev_corr"]))),
                "extra_correct_per_1k": round(1000.0 * float(np.sum(extra & pa["ev_corr"])) / n_eval, 2),
                "extra_wrong_per_1k": round(1000.0 * float(np.sum(extra & (~pa["ev_corr"]))) / n_eval, 2),
                "shared_corr_to_wrong": int(np.sum(shared & ea["ev_corr"] & (~pa["ev_corr"]))),
                "shared_wrong_to_corr": int(np.sum(shared & (~ea["ev_corr"]) & pa["ev_corr"])),
            }
        return by_alpha

    # Budget-constrained head-to-head comparison at joint M=80
    cal_full_tok = float(np.mean(res["full_tok"][0, cal_pos]))
    budget_rows: dict[str, Any] = {}
    for frac in BUDGET_FRACS:
        b_cap = float(frac) * cal_full_tok
        b_eval_cap = float(frac) * full_mean_eval
        cal_ex_b = calibrate_and_eval_arm(
            res["exact_acc"][:, cal_pos], res["exact_corr"][:, cal_pos], res["exact_tok"][:, cal_pos],
            res["exact_acc"][:, eval_pos], res["exact_corr"][:, eval_pos], res["exact_tok"][:, eval_pos],
            (0.10, 0.12, 0.15), n_hypotheses=80, delta=LTT_DELTA, budget_cap=b_cap, free_uncertified=True,
        )
        cal_pa_b = calibrate_and_eval_arm(
            res["pact_acc"][:, cal_pos], res["pact_corr"][:, cal_pos], res["pact_tok"][:, cal_pos],
            res["pact_acc"][:, eval_pos], res["pact_corr"][:, eval_pos], res["pact_tok"][:, eval_pos],
            (0.10, 0.12, 0.15), n_hypotheses=80, delta=LTT_DELTA, budget_cap=b_cap, free_uncertified=True,
        )
        b_by_a: dict[str, Any] = {}
        for a in (0.10, 0.12, 0.15):
            ea, pa = cal_ex_b[a], cal_pa_b[a]
            diff_c100 = _paired_diff_summary(
                eval_gids, ea["ev_acc"] & ea["ev_corr"], pa["ev_acc"] & pa["ev_corr"], n_boot=n_boot, seed=seed, scale=100.0
            )
            b_by_a[f"{a:.2f}"] = {
                "budget_cap_eval_tok": round(b_eval_cap, 1),
                "exact_stop": {
                    "certified": ea["certified"],
                    "correct_per_100": round(ea["correct_per_100"], 2),
                    "coverage_pct": round(ea["coverage"] * 100.0, 2),
                    "risk_pct": round(ea["conditional_risk"] * 100.0, 2) if ea["conditional_risk"] is not None else None,
                    "mean_tok": round(ea["mean_tok"], 1),
                    "within_eval_budget": bool(ea["mean_tok"] <= b_eval_cap + 1e-6),
                },
                "full_pact": {
                    "certified": pa["certified"],
                    "correct_per_100": round(pa["correct_per_100"], 2),
                    "coverage_pct": round(pa["coverage"] * 100.0, 2),
                    "risk_pct": round(pa["conditional_risk"] * 100.0, 2) if pa["conditional_risk"] is not None else None,
                    "mean_tok": round(pa["mean_tok"], 1),
                    "within_eval_budget": bool(pa["mean_tok"] <= b_eval_cap + 1e-6),
                },
                "delta_correct_per_100_ci": diff_c100,
            }
        budget_rows[f"{frac:.2f}"] = b_by_a

    # Symmetric rebuilt-hull check against Exact-Stop at K levels (K in checkpoints)
    hull_checks: dict[str, Any] = {}
    if len(checkpoints) >= 3 and horizon == 8:
        # Prepare calibrated fixed-K Exact-Stop arms at M=40/80
        k_arm_cals: dict[int, dict[float, dict[str, Any]]] = {}
        for k in (2, 4, 6, 8):
            k_paths = [p[:k] for p in paths]
            uk = float(k) / (float(k) + 1.0)
            gk = _data_independent_fixed_grid(uk, MAX_GRID_POINTS)
            rk = evaluate_5arm_paths(k_paths, sfn, (2, k) if k > 2 else (2,), gk, m=1.0, het_tier1_agree=False, assert_exact=True)
            k_arm_cals[k] = calibrate_and_eval_arm(
                rk["exact_acc"][:, cal_pos], rk["exact_corr"][:, cal_pos], rk["exact_tok"][:, cal_pos],
                rk["exact_acc"][:, eval_pos], rk["exact_corr"][:, eval_pos], rk["exact_tok"][:, eval_pos],
                (0.10, 0.12, 0.15, 0.20), n_hypotheses=80, delta=LTT_DELTA, free_uncertified=True,
            )
        cal_pa80 = calibrate_and_eval_arm(
            res["pact_acc"][:, cal_pos], res["pact_corr"][:, cal_pos], res["pact_tok"][:, cal_pos],
            res["pact_acc"][:, eval_pos], res["pact_corr"][:, eval_pos], res["pact_tok"][:, eval_pos],
            (0.10, 0.12, 0.15, 0.20), n_hypotheses=80, delta=LTT_DELTA, free_uncertified=True,
        )
        for a in (0.10, 0.12, 0.15, 0.20):
            pa = cal_pa80[a]
            pts = [(f"Exact_K{k}", k_arm_cals[k][a]["ev_acc"], k_arm_cals[k][a]["ev_tok"]) for k in (2, 4, 6, 8)]
            pts_c = [(f"Exact_K{k}", k_arm_cals[k][a]["ev_acc"] & k_arm_cals[k][a]["ev_corr"], k_arm_cals[k][a]["ev_tok"]) for k in (2, 4, 6, 8)]
            hull_checks[f"{a:.2f}"] = {
                "cov_vs_exact_hull": _eval_hull_delta(eval_gids, pts, pa["ev_acc"], pa["ev_tok"], n_boot=n_boot, seed=seed),
                "correct100_vs_exact_hull": _eval_hull_delta(eval_gids, pts_c, pa["ev_acc"] & pa["ev_corr"], pa["ev_tok"], n_boot=n_boot, seed=seed),
            }

    return {
        "pair_name": name,
        "checkpoints": list(checkpoints),
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
        "m80_joint": _run_for_M(80),
        "m40_single_arm": _run_for_M(40),
        "budget_constrained_m80": budget_rows,
        "rebuilt_exact_hull_ci": hull_checks,
    }


def _run_orthogonal_shape_and_protocol(
    name: str,
    paths: list[list[dict[str, Any]]],
    gids: list[str],
    sfn: Any,
    dev_paths: list[list[dict[str, Any]]],
    dev_gids: list[str],
    dev_sfn: Any,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Run orthogonal controls: curve shapes at fixed M=40 + test-level isolation + Dev-Fixed-Start & Split-FST."""
    # Evaluate 3-tier 2->4->8 trajectories using fixed terminal grid
    from scripts.run_pact_mechanism_suite import _calibrate_3tier_tuples, _eval_3tier_tuples

    cal_gids, _ = _split_group_ids_50_50(gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)

    def _extract_3tier(p_list: list[list[dict[str, Any]]], fn: Any) -> dict[str, np.ndarray]:
        n_p = len(p_list)
        out = {
            f"{k}_{f}": np.zeros(n_p, dtype=(bool if f in ("can", "y") else np.float64))
            for k in (2, 4, 8) for f in ("can", "s", "y", "tok")
        }
        for i, seq in enumerate(p_list):
            ws = [0.0 if t.get("skip_prm") else _clip01(fn(t)) for t in seq[:8]]
            ct = np.cumsum([int(t.get("total_tokens", 0)) for t in seq[:8]], dtype=np.float64)
            for k in (2, 4, 8):
                sub, sw = seq[:k], ws[:k]
                cans = ensure_canonical_answers(sub)
                res, tpcs = compute_tpcs_support(sub, sw, variant="full_tpcs")
                has = res["majority_answer"] is not None
                if k == 2:
                    ok0 = (not sub[0].get("is_length_truncated")) and (cans[0] is not None) and (not sub[0].get("skip_prm"))
                    ok1 = (not sub[1].get("is_length_truncated")) and (cans[1] is not None) and (not sub[1].get("skip_prm"))
                    out["2_can"][i] = bool(ok0 and ok1 and cans[0] == cans[1] and has)
                else:
                    out[f"{k}_can"][i] = has
                out[f"{k}_s"][i] = float(tpcs)
                out[f"{k}_y"][i] = bool(has and res["majority_correct"])
                out[f"{k}_tok"][i] = float(ct[k - 1])
        return out

    ext = _extract_3tier(paths, sfn)

    # Equal-M=40 fixed terminal thresholds (raw tau3 aligned to shrink_m1 = (8/9)*g40_m1)
    g40_m1 = _data_independent_fixed_grid(8.0 / 9.0, 40)
    term_raw = g40_m1 * (9.0 / 8.0)
    tuples_by_shape: dict[str, tuple[np.ndarray, int]] = {
        "NoShrink_m0 (M=40)": (np.stack([term_raw, term_raw, term_raw], axis=1), 40),
        "Shrink_m1 (M=40)": (np.stack([np.minimum(1.0, g40_m1 * 1.5), np.minimum(1.0, g40_m1 * 1.25), term_raw], axis=1), 40),
        "Shrink_m0.5 (M=40)": (np.stack([np.minimum(1.0, term_raw * (2.5 / 2.0) * (8.0 / 8.5)), np.minimum(1.0, term_raw * (4.5 / 4.0) * (8.0 / 8.5)), term_raw], axis=1), 40),
        "Add_SqrtK_Matched (M=40)": (
            np.stack(
                [
                    np.minimum(1.0, term_raw + 0.35 * (1.0 / math.sqrt(2.0) - 1.0 / math.sqrt(8.0))),
                    np.minimum(1.0, term_raw + 0.35 * (1.0 / math.sqrt(4.0) - 1.0 / math.sqrt(8.0))),
                    term_raw,
                ],
                axis=1,
            ),
            40,
        ),
    }
    # 40 pre-selected monotone tuples sharing exact terminal levels + 220-tuple MonoGrid10
    g10 = _data_independent_fixed_grid(1.0, 10)
    mono220 = np.asarray([(t1, t2, t3) for i, t3 in enumerate(g10) for j, t2 in enumerate(g10[i:], i) for t1 in g10[j:]], dtype=np.float64)
    idx40 = np.rint(np.linspace(0, len(mono220) - 1, 40)).astype(np.int64)
    tuples_by_shape["Mono_40 (M=40)"] = (mono220[idx40], 40)
    tuples_by_shape["Mono_Grid10 (M=220)"] = (mono220, 220)

    shape_results: dict[str, Any] = {}
    for s_name, (tup, m_hyp) in tuples_by_shape.items():
        chosen = _calibrate_3tier_tuples(
            ext["2_can"][cal_pos], ext["2_s"][cal_pos], ext["2_y"][cal_pos], ext["2_tok"][cal_pos],
            ext["4_can"][cal_pos], ext["4_s"][cal_pos], ext["4_y"][cal_pos], ext["4_tok"][cal_pos],
            ext["8_can"][cal_pos], ext["8_s"][cal_pos], ext["8_y"][cal_pos], ext["8_tok"][cal_pos],
            tup, ALPHAS_CONF, delta=LTT_DELTA,
        )
        rows = {}
        for a in ALPHAS_CONF:
            t_arr = chosen[a][None, :]
            acc_e, corr_e, tok_e = _eval_3tier_tuples(
                ext["2_can"][eval_pos], ext["2_s"][eval_pos], ext["2_y"][eval_pos], ext["2_tok"][eval_pos],
                ext["4_can"][eval_pos], ext["4_s"][eval_pos], ext["4_y"][eval_pos], ext["4_tok"][eval_pos],
                ext["8_can"][eval_pos], ext["8_s"][eval_pos], ext["8_y"][eval_pos], ext["8_tok"][eval_pos],
                t_arr,
            )
            cert = bool(chosen[a][2] <= 1.0 + 1e-9)
            n_acc = int(np.sum(acc_e[0])) if cert else 0
            n_err = int(np.sum(acc_e[0] & (~corr_e[0]))) if cert else 0
            ev_t = tok_e[0] if cert else np.zeros(len(eval_pos), dtype=np.float64)
            rows[f"{a:.2f}"] = {
                "certified": cert,
                "coverage_pct": round(100.0 * n_acc / len(eval_pos), 2),
                "correct_per_100": round(100.0 * float(np.sum(acc_e[0] & corr_e[0])) / len(eval_pos), 2) if cert else 0.0,
                "conditional_risk_pct": round(100.0 * n_err / n_acc, 2) if n_acc > 0 else None,
                "mean_tok": round(float(np.mean(ev_t)), 1),
            }
        shape_results[s_name] = rows

    # Pure multiplicity ablation on identical Shrink_m1 40-tuple grid
    mult_isolation: dict[str, Any] = {}
    s1_tup = tuples_by_shape["Shrink_m1 (M=40)"][0]
    for m_eff in (40, 80, 220, 1000):
        # Compute UCB at delta / m_eff over exact same 40 tuples
        acc_c, corr_c, tok_c = _eval_3tier_tuples(
            ext["2_can"][cal_pos], ext["2_s"][cal_pos], ext["2_y"][cal_pos], ext["2_tok"][cal_pos],
            ext["4_can"][cal_pos], ext["4_s"][cal_pos], ext["4_y"][cal_pos], ext["4_tok"][cal_pos],
            ext["8_can"][cal_pos], ext["8_s"][cal_pos], ext["8_y"][cal_pos], ext["8_tok"][cal_pos],
            s1_tup,
        )
        acc_ev, corr_ev, _tok_ev = _eval_3tier_tuples(
            ext["2_can"][eval_pos], ext["2_s"][eval_pos], ext["2_y"][eval_pos], ext["2_tok"][eval_pos],
            ext["4_can"][eval_pos], ext["4_s"][eval_pos], ext["4_y"][eval_pos], ext["4_tok"][eval_pos],
            ext["8_can"][eval_pos], ext["8_s"][eval_pos], ext["8_y"][eval_pos], ext["8_tok"][eval_pos],
            s1_tup,
        )
        apt = round(max(1e-12, LTT_DELTA / float(m_eff)), 12)
        na_c = np.sum(acc_c, axis=1)
        ne_c = np.sum(acc_c & (~corr_c), axis=1)
        ucb = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), apt) if na > 0 else 1.0 for ne, na in zip(ne_c, na_c)])
        r_m: dict[str, Any] = {}
        for a in ALPHAS_CONF:
            v = np.flatnonzero((na_c > 0) & (ucb <= a))
            if len(v) == 0:
                r_m[f"{a:.2f}"] = {"certified": False, "coverage_pct": 0.0, "correct_per_100": 0.0, "conditional_risk_pct": None}
            else:
                b = max(v.tolist(), key=lambda i: (int(na_c[i]), -float(np.mean(tok_c[i]))))
                na_e = int(np.sum(acc_ev[b]))
                ne_e = int(np.sum(acc_ev[b] & (~corr_ev[b])))
                r_m[f"{a:.2f}"] = {
                    "certified": True,
                    "coverage_pct": round(100.0 * na_e / len(eval_pos), 2),
                    "correct_per_100": round(100.0 * float(np.sum(acc_ev[b] & corr_ev[b])) / len(eval_pos), 2),
                    "conditional_risk_pct": round(100.0 * ne_e / na_e, 2) if na_e > 0 else None,
                }
        mult_isolation[f"delta/{m_eff}"] = r_m

    # Certification Protocol Comparison on BOTH Exact-Stop and Full-PACT:
    #   Bonf_Fixed40 vs Dev_FixedStart_FST (order locked ONLY on Hard-201!) vs Split_FST_Fixed40 (25% target pilot)
    grid40 = _data_independent_fixed_grid(8.0 / 9.0, 40)
    grid40_desc = grid40[::-1].copy()
    dev_res = evaluate_5arm_paths(dev_paths, dev_sfn, (2, 4, 8), grid40_desc, m=1.0, assert_exact=True)
    tgt_res = evaluate_5arm_paths(paths, sfn, (2, 4, 8), grid40_desc, m=1.0, assert_exact=True)

    # Disjoint 25% pilot on cal_pos for Split-FST
    from scripts.run_pact_ab_refinement_suite import _split_pilot_test_indices
    split_p, split_t = _split_pilot_test_indices(gids, cal_pos, pilot_frac=0.25)

    proto_res: dict[str, Any] = {}
    for arm_lbl, acc_k, corr_k, tok_k in (
        ("ExactStop", "exact_acc", "exact_corr", "exact_tok"),
        ("FullPACT", "pact_acc", "pact_corr", "pact_tok"),
    ):
        arm_proto: dict[str, Any] = {}
        dev_na = np.sum(dev_res[acc_k], axis=1)
        dev_ne = np.sum(dev_res[acc_k] & (~dev_res[corr_k]), axis=1)
        dev_r = np.where(dev_na > 0, dev_ne / np.maximum(1, dev_na), 1.0)

        cal_na = np.sum(tgt_res[acc_k][:, cal_pos], axis=1)
        cal_ne = np.sum(tgt_res[acc_k][:, cal_pos] & (~tgt_res[corr_k][:, cal_pos]), axis=1)
        bonf_ucb = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), round(LTT_DELTA / 40, 12)) if na > 0 else 1.0 for ne, na in zip(cal_ne, cal_na)])
        full_ucb = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), LTT_DELTA) if na > 0 else 1.0 for ne, na in zip(cal_ne, cal_na)])

        sp_na = np.sum(tgt_res[acc_k][:, split_p], axis=1)
        sp_ne = np.sum(tgt_res[acc_k][:, split_p] & (~tgt_res[corr_k][:, split_p]), axis=1)
        sp_r = np.where(sp_na > 0, sp_ne / np.maximum(1, sp_na), 1.0)
        st_na = np.sum(tgt_res[acc_k][:, split_t], axis=1)
        st_ne = np.sum(tgt_res[acc_k][:, split_t] & (~tgt_res[corr_k][:, split_t]), axis=1)
        st_ucb = np.asarray([_clopper_pearson_upper_cached(int(ne), int(na), LTT_DELTA) if na > 0 else 1.0 for ne, na in zip(st_ne, st_na)])

        for pname in ("Bonf_Fixed40", "Dev_FixedStart_FST", "Split_FST_Fixed40"):
            p_rows: dict[str, Any] = {}
            for a in ALPHAS_CONF:
                chosen = -1
                if pname == "Bonf_Fixed40":
                    v = np.flatnonzero((cal_na > 0) & (bonf_ucb <= a))
                    if len(v) > 0:
                        chosen = max(v.tolist(), key=lambda i: (int(cal_na[i]), -i))
                elif pname == "Dev_FixedStart_FST":
                    min_z = math.ceil(math.log(LTT_DELTA) / math.log(max(1e-12, 1.0 - a)))
                    need_dev = max(2, math.ceil((min_z / max(1, len(cal_pos))) * len(dev_paths)))
                    cand_s = np.flatnonzero((dev_na >= need_dev) & (dev_r <= 0.85 * a))
                    s_idx = int(cand_s[0]) if len(cand_s) > 0 else (len(grid40_desc) - 1)
                    b_n = -1
                    for idx in range(s_idx, len(grid40_desc)):
                        if cal_na[idx] == 0 or full_ucb[idx] > a:
                            break
                        if cal_na[idx] >= b_n:
                            b_n, chosen = int(cal_na[idx]), idx
                else:
                    min_z = math.ceil(math.log(LTT_DELTA) / math.log(max(1e-12, 1.0 - a)))
                    need_sp = max(2, math.ceil(min(0.95, (min_z / max(1, len(split_t))) * 1.15) * len(split_p)))
                    cand_s = np.flatnonzero((sp_na >= need_sp) & (sp_r <= 0.85 * a))
                    if len(cand_s) == 0:
                        cand_s = np.flatnonzero(sp_na >= need_sp)
                    s_idx = int(cand_s[0]) if len(cand_s) > 0 else (len(grid40_desc) - 1)
                    b_n = -1
                    for idx in range(s_idx, len(grid40_desc)):
                        if st_na[idx] == 0 or st_ucb[idx] > a:
                            break
                        if st_na[idx] >= b_n:
                            b_n, chosen = int(st_na[idx]), idx

                cert = chosen >= 0
                if cert:
                    na_e = int(np.sum(tgt_res[acc_k][chosen, eval_pos]))
                    nc_e = int(np.sum(tgt_res[acc_k][chosen, eval_pos] & tgt_res[corr_k][chosen, eval_pos]))
                    ne_e = na_e - nc_e
                    tok_e = float(np.mean(tgt_res[tok_k][chosen, eval_pos]))
                else:
                    na_e, nc_e, ne_e, tok_e = 0, 0, 0, 0.0
                p_rows[f"{a:.2f}"] = {
                    "certified": cert,
                    "coverage_pct": round(100.0 * na_e / len(eval_pos), 2),
                    "correct_per_100": round(100.0 * nc_e / len(eval_pos), 2),
                    "conditional_risk_pct": round(100.0 * ne_e / na_e, 2) if na_e > 0 else None,
                    "mean_tok": round(tok_e, 1),
                    "pilot_overhead_groups": len(split_p) if pname == "Split_FST_Fixed40" else 0,
                }
            arm_proto[pname] = p_rows
        proto_res[arm_lbl] = arm_proto

    return {
        "cohort": name,
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
        "equal_M40_shapes": shape_results,
        "multiplicity_isolation_shrink_m1": mult_isolation,
        "protocols_dev_and_split_fst": proto_res,
    }


def _compute_binomial_power_table(
    cal_q: float,
    cal_r: float,
    *,
    alpha: float = 0.10,
    delta: float = 0.10,
) -> dict[str, Any]:
    """Exact finite-sample binomial certification power across N and M."""
    table: dict[str, dict[str, float]] = {}
    for n_cal in (100, 200, 455, 600, 750, 900):
        row: dict[str, float] = {}
        n_arr = np.arange(1, n_cal + 1)
        for m_hyp in (40, 80, 220):
            u = delta / float(m_hyp)
            cutoff = binom.ppf(u, n_arr, alpha)
            cutoff -= binom.cdf(cutoff, n_arr, alpha) > u
            power = float(binom.pmf(n_arr, n_cal, cal_q) @ binom.cdf(cutoff, n_arr, cal_r))
            row[f"M={m_hyp}"] = round(power * 100.0, 2)
        table[f"N={n_cal}"] = row
    return {"q": round(cal_q, 4), "r": round(cal_r, 4), "alpha": alpha, "delta": delta, "table_pct": table}


def run_stage_p0c(cohorts: dict[str, dict[str, Any]], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Run P0-C: Symmetric Exact-Stop vs Full-PACT primary tests & orthogonal controls."""
    pooled_math = _build_pooled_math(cohorts, ("Hard-201", "frozen200", "fresh2025", "BlindDeepMath-100", "Blind2026-90", "P1_Blind120", "B1_New140"))
    blind260 = _merge_blind260(cohorts["P1_Blind120"], cohorts["B1_New140"])
    blindmath220, _ = _build_blindmath220_dataset(cohorts["BlindDeepMath-100"], cohorts["P1_Blind120"])

    targets_het: list[tuple[str, dict[str, Any], tuple[int, ...]]] = [
        ("Pooled-Math-911::248", pooled_math, (2, 4, 8)),
        ("Pooled-Math-911::2468", pooled_math, (2, 4, 6, 8)),
        ("GPQA-Diamond::248", cohorts["GPQA-Diamond"], (2, 4, 8)),
        ("BlindOmniCert-260::248", blind260, (2, 4, 8)),
        ("BlindMath-220::248", blindmath220, (2, 4, 8)),
        ("frozen200::248", cohorts["frozen200"], (2, 4, 8)),
        ("Hard-201::248", cohorts["Hard-201"], (2, 4, 8)),
        ("DS_GLM_frozen200::248", cohorts["DS_GLM_frozen200"], (2, 4, 8)),
        ("Llama_frozen200::248", cohorts["Llama_frozen200"], (2, 4, 8)),
    ]
    sym_comparisons: dict[str, Any] = {}
    for label, ds, ck in targets_het:
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sym_comparisons[label] = _eval_symmetric_pair(
            label, paths, gids, _clipped_sfn(ds["wmaps"]["p_adapt"]), ck, het_tier1_agree=True, n_boot=n_boot, seed=seed
        )

    for fam_lbl, fam_code in (("Pooled-Math-911::Homo124-DS", "A"), ("Pooled-Math-911::Homo124-Q38", "B")):
        paths, gids, _ = _extract_paths_and_gids(pooled_math, mode="homo", family=fam_code, max_per_fam=4)
        sym_comparisons[fam_lbl] = _eval_symmetric_pair(
            fam_lbl, paths, gids, _clipped_sfn(pooled_math["wmaps"]["p_adapt"]), (1, 2, 4), het_tier1_agree=False, n_boot=n_boot, seed=seed
        )

    # Orthogonal controls
    dev_paths, dev_gids, _ = _extract_paths_and_gids(cohorts["Hard-201"], mode="het", max_per_fam=4)
    dev_sfn = _clipped_sfn(cohorts["Hard-201"]["wmaps"]["p_adapt"])
    ortho_controls: dict[str, Any] = {}
    for cname, ds in (("Pooled-Math-911", pooled_math), ("frozen200", cohorts["frozen200"]), ("GPQA-Diamond", cohorts["GPQA-Diamond"]), ("Hard-201", cohorts["Hard-201"])):
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        ortho_controls[cname] = _run_orthogonal_shape_and_protocol(
            cname, paths, gids, _clipped_sfn(ds["wmaps"]["p_adapt"]), dev_paths, dev_gids, dev_sfn, n_boot=n_boot, seed=seed
        )

    # Power design table grounded in Pooled-Math-911 observed operating points at alpha=0.10 & 0.15
    pm_10 = sym_comparisons["Pooled-Math-911::248"]["m80_joint"]["0.10"]["full_pact"]
    q_emp = max(0.05, pm_10["coverage_pct"] / 100.0)
    r_emp = pm_10["conditional_risk_pct"] / 100.0 if pm_10["conditional_risk_pct"] is not None else 0.05
    power_tables = {
        "pooled_math_empirical_a010": _compute_binomial_power_table(q_emp, r_emp, alpha=0.10, delta=0.10),
        "design_scenario_q70_r05": _compute_binomial_power_table(0.70, 0.05, alpha=0.10, delta=0.10),
        "design_scenario_q70_r08": _compute_binomial_power_table(0.70, 0.08, alpha=0.10, delta=0.10),
    }

    return {
        "symmetric_head_to_head": sym_comparisons,
        "orthogonal_shape_mult_protocol": ortho_controls,
        "power_design_tables": power_tables,
    }


# ---------------------------------------------------------------------------
# Stage P1: Cross-Task, Cross-Model & Modern Baseline Comparisons
# ---------------------------------------------------------------------------


def _eval_modern_matrix_on_cohort(
    label: str,
    paths: list[list[dict[str, Any]]],
    gids: list[str],
    sfn: Any,
    checkpoints: tuple[int, ...],
    *,
    het_tier1_agree: bool,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compare Full-PACT, Exact-Stop, ESC, ASC, ReASC-style, Dual-Threshold, Fixed-K under native & unified LTT."""
    horizon = checkpoints[-1]
    u_max = float(horizon) / (float(horizon) + 1.0)
    grid = _data_independent_fixed_grid(u_max, MAX_GRID_POINTS)
    res5 = evaluate_5arm_paths(paths, sfn, checkpoints, grid, m=1.0, het_tier1_agree=het_tier1_agree, assert_exact=True)
    mod = eval_modern_baselines_paths(paths, sfn, checkpoints, m=1.0)

    cal_gids, _ = _split_group_ids_50_50(gids)
    cal_set = set(cal_gids)
    cal_pos = np.asarray([i for i, g in enumerate(gids) if g in cal_set], dtype=np.int64)
    eval_pos = np.asarray([i for i, g in enumerate(gids) if g not in cal_set], dtype=np.int64)
    eval_gids = [gids[int(i)] for i in eval_pos]

    # Native uncalibrated performance on eval split
    native_summary: dict[str, Any] = {}
    for mkey in ("esc", "asc", "reas"):
        d = mod[mkey]
        has_e = d["has"][eval_pos]
        corr_e = d["corr"][eval_pos]
        na = int(np.sum(has_e))
        ne = int(np.sum(has_e & (~corr_e)))
        native_summary[mkey] = {
            "coverage_pct": round(100.0 * na / len(eval_pos), 2),
            "correct_per_100": round(100.0 * float(np.sum(has_e & corr_e)) / len(eval_pos), 2),
            "conditional_risk_pct": round(100.0 * ne / na, 2) if na > 0 else None,
            "mean_tok": round(float(np.mean(d["tok"][eval_pos])), 1),
            "mean_k": round(float(np.mean(d["k_end"][eval_pos])), 2),
        }
    # Evaluate raw majority at final K & intermediate K/2 from seq
    for k_f in (checkpoints[len(checkpoints) // 2], horizon):
        accs_k = []
        toks_k = []
        for idx in eval_pos.tolist():
            sub = paths[idx][:k_f]
            ws = [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in sub]
            r, _ = compute_tpcs_support(sub, ws, variant="full_tpcs")
            has = r["majority_answer"] is not None
            accs_k.append(bool(has and r["majority_correct"]))
            toks_k.append(sum(int(t.get("total_tokens", 0)) for t in sub))
        native_summary[f"fixed_K{k_f}"] = {
            "coverage_pct": 100.0,
            "correct_per_100": round(100.0 * float(np.mean(accs_k)), 2),
            "conditional_risk_pct": round(100.0 * (1.0 - float(np.mean(accs_k))), 2),
            "mean_tok": round(float(np.mean(toks_k)), 1),
            "mean_k": float(k_f),
        }

    # Unified LTT-certified evaluation across all methods (M=40 each for fair single-method comparison)
    tensors_by_method: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {
        "Full_PACT": (res5["pact_acc"], res5["pact_corr"], res5["pact_tok"], 40),
        "Exact_Stop": (res5["exact_acc"], res5["exact_corr"], res5["exact_tok"], 40),
    }
    for nm, disp in (("esc", "ESC_LTT"), ("asc", "ASC_LTT"), ("reas", "ReASC_LTT")):
        d = mod[nm]
        a_m, c_m, t_m = make_static_ltt_tensors(d["has"], d["corr"], d["conf"], d["tok"], grid)
        tensors_by_method[disp] = (a_m, c_m, t_m, 40)
    dt = mod["dual_thr"]
    tensors_by_method["DualThr_LTT"] = (dt["acc"], dt["corr"], dt["tok"], len(dt["pairs"]))

    alphas_p1 = (0.10, 0.15, 0.20)
    ltt_table: dict[str, Any] = {f"{a:.2f}": {} for a in alphas_p1}
    raw_cals: dict[str, Any] = {}
    for nm, (am, cm, tm, nh) in tensors_by_method.items():
        raw_cals[nm] = calibrate_and_eval_arm(
            am[:, cal_pos], cm[:, cal_pos], tm[:, cal_pos],
            am[:, eval_pos], cm[:, eval_pos], tm[:, eval_pos],
            alphas_p1, n_hypotheses=nh, delta=LTT_DELTA, free_uncertified=True,
        )
    for a in alphas_p1:
        ak = f"{a:.2f}"
        pact_ev = raw_cals["Full_PACT"][a]
        for nm in tensors_by_method:
            ev = raw_cals[nm][a]
            diff_vs_nm = (
                _paired_diff_summary(
                    eval_gids, ev["ev_acc"] & ev["ev_corr"], pact_ev["ev_acc"] & pact_ev["ev_corr"], n_boot=n_boot, seed=seed, scale=100.0
                )
                if nm != "Full_PACT"
                else None
            )
            ltt_table[ak][nm] = {
                "certified": ev["certified"],
                "coverage_pct": round(ev["coverage"] * 100.0, 2),
                "correct_per_100": round(ev["correct_per_100"], 2),
                "conditional_risk_pct": round(ev["conditional_risk"] * 100.0, 2) if ev["conditional_risk"] is not None else None,
                "mean_tok": round(ev["mean_tok"], 1),
                "pact_minus_method_c100_ci": diff_vs_nm,
            }

    return {
        "label": label,
        "checkpoints": list(checkpoints),
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
        "native_uncalibrated": native_summary,
        "unified_ltt_m40": ltt_table,
    }


def _reconcile_b3v2_live() -> dict[str, Any]:
    """Exact log-level reconciliation of B3 v2 3-arm live concurrent throughput run."""
    b3_dir = REPO_ROOT / "results" / "pact_b3_v2_batch_throughput"
    rep = json.loads((b3_dir / "pact_b3_v2_report.json").read_text(encoding="utf-8"))
    k4 = rep["Fixed_K4"]
    pa = rep["CertPACT_Tri248_m1.0"]
    k8 = rep["Fixed_K8"]

    # Check retries/errors in traces jsonl if logged
    p_traces = [json.loads(l) for l in (b3_dir / "b3v2_certpact_traces.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    retries_pact = sum(int(r.get("retry_count", 0)) for r in p_traces)
    p_runs = [json.loads(l) for l in (b3_dir / "b3v2_certpact_runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    outlier_removed_wall = max((float(r["wall_total_s"]) for r in p_runs), default=0.0)
    return {
        "n_problems": rep["n_problems"],
        "concurrency": rep["concurrency"],
        "tau": rep["tau"],
        "shrink_m": rep["shrink_m"],
        "Fixed_K4": {"calls": k4["total_api_calls"], "tokens": k4["total_tokens"], "makespan_s": k4["makespan_s"], "p50_s": k4["prob_wall_p50_s"], "p95_s": k4["prob_wall_p95_s"]},
        "CertPACT": {"calls": pa["total_api_calls"], "tokens": pa["total_tokens"], "makespan_s": pa["makespan_s"], "p50_s": pa["prob_wall_p50_s"], "p95_s": pa["prob_wall_p95_s"], "prm_http_sum_s": pa["prm_http_sum_s"], "prm_gpu_sum_s": pa["prm_gpu_sum_s"], "logged_trace_retries": retries_pact, "exit_reasons": pa["exit_reasons"], "max_single_prob_wall_s": round(outlier_removed_wall, 1)},
        "Fixed_K8": {"calls": k8["total_api_calls"], "tokens": k8["total_tokens"], "makespan_s": k8["makespan_s"], "p50_s": k8["prob_wall_p50_s"], "p95_s": k8["prob_wall_p95_s"]},
        "token_saving_vs_k8_pct": round(100.0 * (1.0 - pa["total_tokens"] / k8["total_tokens"]), 2),
        "token_diff_vs_k4_pct": round(100.0 * (pa["total_tokens"] / k4["total_tokens"] - 1.0), 2),
        "requests_saved_vs_k8": k8["total_api_calls"] - pa["total_api_calls"],
    }


def run_stage_p1(cohorts: dict[str, dict[str, Any]], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Run P1: Cross-task (Math vs GPQA), cross-model, cross-verifier, modern baselines, & B3 v2 reconciliation."""
    pooled_math = _build_pooled_math(cohorts, ("Hard-201", "frozen200", "fresh2025", "BlindDeepMath-100", "Blind2026-90", "P1_Blind120", "B1_New140"))
    configs: list[tuple[str, dict[str, Any], str, str, tuple[int, ...], bool]] = [
        ("Pooled-Math-911 (Het 2->4->8)", pooled_math, "het", "p_adapt", (2, 4, 8), True),
        ("GPQA-Diamond Science (Het 2->4->8)", cohorts["GPQA-Diamond"], "het", "p_adapt", (2, 4, 8), True),
        ("DS_GLM_frozen200 (Het 2->4->8)", cohorts["DS_GLM_frozen200"], "het", "p_adapt", (2, 4, 8), True),
        ("Llama_frozen200 (Llama-PRM 2->4->8)", cohorts["Llama_frozen200"], "het", "p_adapt", (2, 4, 8), True),
        ("frozen200 (RF_7B 2->4->8)", cohorts["frozen200"], "het", "RF_7B_last", (2, 4, 8), True),
        ("frozen200 (RF_1.5B 2->4->8)", cohorts["frozen200"], "het", "RF_1.5B_last", (2, 4, 8), True),
        ("Pooled-Math-911 (Homo DS 1->2->4)", pooled_math, "homo_A", "p_adapt", (1, 2, 4), False),
        ("Pooled-Math-911 (Homo Q38 1->2->4)", pooled_math, "homo_B", "p_adapt", (1, 2, 4), False),
        ("frozen200 (Homo GLM-5.3 1->2->4)", cohorts["DS_GLM_frozen200"], "homo_GLM", "p_adapt", (1, 2, 4), False),
    ]
    out_matrix: dict[str, Any] = {}
    for label, ds, mode_tag, skey, ck, h_agree in configs:
        if mode_tag == "het":
            paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        else:
            fam = mode_tag.split("_", 1)[1]
            paths, gids, _ = _extract_paths_and_gids(ds, mode="homo", family=fam, max_per_fam=4)
        out_matrix[label] = _eval_modern_matrix_on_cohort(
            label, paths, gids, _clipped_sfn(ds["wmaps"][skey]), ck, het_tier1_agree=h_agree, n_boot=n_boot, seed=seed
        )

    return {
        "cross_task_model_modern_baselines": out_matrix,
        "b3v2_live_reconciliation": _reconcile_b3v2_live(),
    }


# ---------------------------------------------------------------------------
# Stage P2: Refutable Pre-Deployment Predictors (Cost Decomp & 3-Way Strategy)
# ---------------------------------------------------------------------------


def _fit_ridge(X: np.ndarray, y: np.ndarray, reg: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu = np.mean(X, axis=0)
    sd = np.maximum(1e-6, np.std(X, axis=0))
    Xn = (X - mu) / sd
    d = Xn.shape[1]
    Xa = np.column_stack([Xn, np.ones(len(Xn))])
    pen = np.eye(d + 1) * reg
    pen[-1, -1] = 0.0
    w = np.linalg.solve(Xa.T @ Xa + pen, Xa.T @ y)
    return mu, sd, w[:-1], float(w[-1])


def _pred_ridge(X: np.ndarray, model: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu, sd, w, b = model
    return ((X - mu) / sd) @ w + b


def _extract_cell_features(
    paths: list[list[dict[str, Any]]],
    sfn: Any,
    tau: float,
    checkpoints: tuple[int, ...],
    *,
    prefix_observe_k: int = 4,
    het_tier1_agree: bool = True,
) -> dict[str, Any]:
    """Compute strictly non-leaking prefix observables (<=prefix_observe_k) + forward 1-step K=6 causal projection."""
    horizon = checkpoints[-1]
    cutoff = (float(horizon) + 1.0) * float(tau)
    res5 = evaluate_5arm_paths(paths, sfn, checkpoints, np.asarray([tau]), m=1.0, het_tier1_agree=het_tier1_agree, assert_exact=True)

    obs_agree = []
    obs_early_pass = []
    obs_rej_k2 = []
    obs_rej_k4 = []
    obs_d0_term = []
    obs_d1_term = []
    obs_pred_rec_k6 = []
    obs_pred_del_k6 = []
    obs_mean_score_obs = []
    obs_trunc_rate = []
    obs_k1_tok = []
    obs_k2_tok = []

    obs_valid_scores: list[float] = []
    obs_top_probs: list[float] = []
    k4_states: list[tuple[dict[str, float], str]] = []

    for tr in paths:
        sub_obs = tr[:prefix_observe_k]
        ws_obs = [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in sub_obs]
        cans_obs = ensure_canonical_answers(sub_obs)
        ct = np.cumsum([int(t.get("total_tokens", 0)) for t in sub_obs], dtype=np.float64)
        k1 = checkpoints[0]
        obs_k1_tok.append(float(ct[k1 - 1]))
        obs_k2_tok.append(float(ct[min(prefix_observe_k, len(sub_obs)) - 1]))

        _, tpcs1 = compute_tpcs_support(sub_obs[:k1], ws_obs[:k1], variant="full_tpcs")
        s1 = float(tpcs1) * (float(k1) / (float(k1) + 1.0))
        c1 = cans_obs[:k1]
        agree = (len({x for x in c1 if x is not None}) == 1 and all(x is not None for x in c1)) if k1 > 1 else (c1[0] is not None)
        obs_agree.append(1.0 if agree else 0.0)
        obs_early_pass.append(1.0 if (agree and s1 >= tau) else 0.0)

        masses_k2: dict[str, float] = {}
        for t, c, w in zip(sub_obs[:2], cans_obs[:2], ws_obs[:2], strict=True):
            if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm")):
                masses_k2[c] = masses_k2.get(c, 0.0) + w
        locked2, act2 = prefix_decisions_safe(masses_k2, horizon - 2, cutoff)
        rej2 = act2 == "reject"
        obs_rej_k2.append(1.0 if rej2 else 0.0)
        d0_v = 1.0 if (act2 != "continue" and not locked2) else (-1.0 if (locked2 and act2 == "continue") else 0.0)
        obs_d0_term.append(d0_v)

        masses: dict[str, float] = {}
        counts_k4: dict[str, int] = {}
        for t, c, w in zip(sub_obs, cans_obs, ws_obs, strict=True):
            if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm")):
                masses[c] = masses.get(c, 0.0) + w
                counts_k4[c] = counts_k4.get(c, 0) + 1
                obs_valid_scores.append(float(w))
        locked4, act4 = prefix_decisions_safe(masses, horizon - len(sub_obs), cutoff)
        obs_rej_k4.append(1.0 if act4 == "reject" else 0.0)
        # Monotonicity guarantees J_1=1 whenever act2 != continue
        j1 = act4 != "continue"
        d1_v = 1.0 if (j1 and not locked4) else (-1.0 if (locked4 and not j1) else 0.0)
        obs_d1_term.append(d1_v)

        obs_mean_score_obs.append(float(np.mean(ws_obs)))
        obs_trunc_rate.append(float(np.mean([1.0 if t.get("is_length_truncated") else 0.0 for t in sub_obs])))

        if counts_k4:
            obs_top_probs.append(max(counts_k4.values()) / max(1, len(sub_obs)))
        else:
            obs_top_probs.append(0.25)
        k4_states.append((masses, act4))

    # Forward causal projection from K<=4 state into unseen K=6 checkpoint (including J_1=1 paths!)
    mean_v = float(np.mean(obs_valid_scores)) if obs_valid_scores else 0.5
    p_valid = 1.0 - float(np.mean(obs_trunc_rate))
    p_lead = min(0.85, max(0.25, float(np.mean(obs_top_probs)) * p_valid))
    p_rival = max(0.05, (1.0 - p_lead) * p_valid * 0.6)
    p_miss = max(0.0, 1.0 - p_lead - p_rival)
    probs3 = (p_lead, p_rival, p_miss)
    for masses4, act4 in k4_states:
        rec6, del6 = 0.0, 0.0
        winner = max(masses4, key=lambda k: masses4[k], default=None)
        rival = max((k for k in masses4 if k != winner), key=lambda k: masses4[k], default=None)
        for o1, p1 in enumerate(probs3):
            for o2, p2 in enumerate(probs3):
                m6 = dict(masses4)
                for o in (o1, o2):
                    if o == 0 and winner is not None:
                        m6[winner] = m6.get(winner, 0.0) + mean_v
                    elif o == 1:
                        rk = rival if rival is not None else "__new_r"
                        m6[rk] = m6.get(rk, 0.0) + mean_v
                locked6, act6 = prefix_decisions_safe(m6, horizon - 6, cutoff)
                j2 = (act4 != "continue") or (act6 != "continue")
                w_prob = p1 * p2
                if j2 and not locked6:
                    rec6 += w_prob
                elif locked6 and not j2:
                    del6 += w_prob
        obs_pred_rec_k6.append(rec6)
        obs_pred_del_k6.append(del6)

    # Full 3-stage Corollary 1d analytic cost decomposition (% of H=8 tokens; d_0=d_1=d_2=25%)
    est_2468_analytic_pct = 25.0 * (
        float(np.mean(obs_d0_term))
        + float(np.mean(obs_d1_term))
        + float(np.mean(obs_pred_rec_k6))
        - float(np.mean(obs_pred_del_k6))
    )

    full_sum = max(1.0, float(np.sum(res5["full_tok"][0])))
    signed_diff_pct = 100.0 * float(np.sum(res5["vote_tok"][0]) - np.sum(res5["exact_tok"][0])) / full_sum
    exact_sav_pct = 100.0 * (1.0 - float(np.sum(res5["exact_tok"][0])) / full_sum)
    pact_sav_pct = 100.0 * (1.0 - float(np.sum(res5["pact_tok"][0])) / full_sum)
    return {
        "features": np.asarray(
            [
                float(np.mean(obs_agree)),
                float(np.mean(obs_early_pass)),
                float(np.mean(obs_d0_term)),
                float(np.mean(obs_d1_term)),
                float(np.mean(obs_pred_rec_k6)),
                float(np.mean(obs_pred_del_k6)),
                est_2468_analytic_pct,
                float(np.mean(obs_mean_score_obs)),
                float(np.mean(obs_trunc_rate)),
                float(tau),
                float(np.mean(obs_k2_tok) / max(1.0, float(np.mean(obs_k1_tok)))),
            ],
            dtype=np.float64,
        ),
        "est_2468_analytic_pct": est_2468_analytic_pct,
        "signed_cv_minus_cs_pct": signed_diff_pct,
        "recovered_pp": 100.0 * float(np.sum(res5["recovered_tok"][0])) / full_sum,
        "delayed_pp": 100.0 * float(np.sum(res5["delayed_tok"][0])) / full_sum,
        "exact_sav_pct": exact_sav_pct,
        "pact_sav_pct": pact_sav_pct,
        "res5": res5,
    }


def _deployment_utility(
    ev: dict[str, Any],
    is_parallel_fixed: bool,
    k_end_vec: np.ndarray,
    full_tok_eval: float,
    *,
    c_ratio: float,
    lam_lat: float,
    alpha: float,
    budget_frac: float,
) -> dict[str, Any]:
    """Evaluate realized deployment utility and compliance for one strategy on target eval split."""
    if not ev["certified"]:
        return {"utility": 0.0, "c100": 0.0, "certified": False, "risk_ok_strict": True, "budget_ok": True, "eff_cost": 0.0}
    mean_gen_tok = float(ev["mean_tok"])
    mean_k = float(np.mean(k_end_vec))
    gen_norm = mean_gen_tok / max(1.0, full_tok_eval)
    ver_norm = float(c_ratio) * (mean_k / 8.0)
    if is_parallel_fixed:
        n_rounds = 1.0
    else:
        n_rounds = 1.0 + float(np.mean(k_end_vec > 2.1)) + float(np.mean(k_end_vec > 4.1))
    lat_pen = float(lam_lat) * max(0.0, n_rounds - 1.0)
    eff_cost = gen_norm + ver_norm + lat_pen
    budget_ok = eff_cost <= float(budget_frac) + 1e-6
    r_emp = ev["conditional_risk"]
    c100 = float(ev["correct_per_100"])
    util = (c100 - 15.0 * (ver_norm + lat_pen)) if budget_ok else -1e6
    return {
        "utility": float(util),
        "c100": float(c100),
        "certified": True,
        "risk_ok_strict": bool(True if r_emp is None else float(r_emp) <= float(alpha)),
        "budget_ok": bool(budget_ok),
        "eff_cost": float(eff_cost),
    }


def run_stage_p2(cohorts: dict[str, dict[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Run P2: Refutable predictors for (A1) cross-checkpoint C_V-C_S, (A2) LODO C_V-C_S, & (B) 3-way deployment selector."""
    # Build 13 (domain, generator, verifier) heterogeneous/homogeneous cells
    cell_specs: list[tuple[str, dict[str, Any], str, str, tuple[int, ...], bool]] = [
        ("Hard-201", cohorts["Hard-201"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("frozen200", cohorts["frozen200"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("GPQA-Diamond", cohorts["GPQA-Diamond"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("fresh2025", cohorts["fresh2025"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("BlindDeepMath-100", cohorts["BlindDeepMath-100"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("Blind2026-90", cohorts["Blind2026-90"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("P1_Blind120", cohorts["P1_Blind120"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("B1_New140", cohorts["B1_New140"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("DS_GLM_frozen200", cohorts["DS_GLM_frozen200"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("Llama_frozen200", cohorts["Llama_frozen200"], "het", "p_adapt", (2, 4, 6, 8), True),
        ("Homo-DS-frozen200", cohorts["frozen200"], "homo_A", "p_adapt", (1, 2, 4), False),
        ("Homo-Q38-frozen200", cohorts["frozen200"], "homo_B", "p_adapt", (1, 2, 4), False),
        ("Homo-GLM-frozen200", cohorts["DS_GLM_frozen200"], "homo_GLM", "p_adapt", (1, 2, 4), False),
    ]

    cell_data: dict[str, tuple[list[list[dict[str, Any]]], list[str], Any, tuple[int, ...], bool]] = {}
    for cname, ds, mode_t, skey, ck, h_ag in cell_specs:
        if mode_t == "het":
            paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        else:
            paths, gids, _ = _extract_paths_and_gids(ds, mode="homo", family=mode_t.split("_", 1)[1], max_per_fam=4)
        cell_data[cname] = (paths, gids, _clipped_sfn(ds["wmaps"][skey]), ck, h_ag)

    # ------------------------------------------------------------------
    # P2-A1: Cross-Checkpoint & Cross-Threshold Causal Predictor
    # Observe ONLY 2->4->8 (or K<=4 prefix) on n_p pilot questions; predict (C_V - C_S)/C_full on unseen 2->4->6->8 & tau' in {0.50, 0.6368, 0.72}
    # ------------------------------------------------------------------
    het_names = [c[0] for c in cell_specs if c[2] == "het"]
    source_rows_X: list[np.ndarray] = []
    source_rows_y: list[float] = []
    source_rows_cname: list[str] = []
    for cname in het_names:
        paths, gids, sfn, _, h_ag = cell_data[cname]
        for tau in (0.50, 0.58, 0.6368, 0.72):
            ext = _extract_cell_features(paths, sfn, tau, (2, 4, 6, 8), prefix_observe_k=4, het_tier1_agree=h_ag)
            source_rows_X.append(ext["features"])
            source_rows_y.append(ext["signed_cv_minus_cs_pct"])
            source_rows_cname.append(cname)

    X_all = np.vstack(source_rows_X)
    y_all = np.asarray(source_rows_y, dtype=np.float64)

    # Evaluate LODO Analytic_Decomp (0-Fit) & LODO-Calibrated Decomposition (n_p=25 -> predict held-out N-25 at 2->4->6->8)
    lodo_results: dict[str, Any] = {}
    rng_p2 = random.Random(seed + 2026)
    errs_analytic, errs_src, errs_agree, errs_pilot_mean, errs_calib = [], [], [], [], []
    hits_analytic, hits_src, hits_agree, hits_pilot_mean, hits_calib = [], [], [], [], []
    pi90_cov_calib = []

    for held_cname in het_names:
        train_mask = np.asarray([c != held_cname for c in source_rows_cname], dtype=bool)
        if "frozen200" in held_cname:
            train_mask &= np.asarray(["frozen200" not in c for c in source_rows_cname], dtype=bool)
        X_tr, y_tr = X_all[train_mask], y_all[train_mask]
        tr_cnames = [c for c, m in zip(source_rows_cname, train_mask) if m]
        src_mean = float(np.mean(y_tr))
        # LODO calibration features: [est_2468_analytic_pct (col 6), d0 (col 2), d1 (col 3), rec6 (col 4), del6 (col 5), tau (col 9)]
        decomp_cols = [2, 3, 4, 5, 6, 9]
        ridge_calib = _fit_ridge(X_tr[:, decomp_cols], y_tr, reg=4.0)
        ridge_agree = _fit_ridge(X_tr[:, [0, 9]], y_tr, reg=2.0)

        # Inner LODO residual quantile on source domains for calibrated 90% PI
        inner_resids: list[float] = []
        for ic in sorted(set(tr_cnames)):
            im_tr = np.asarray([c != ic for c in tr_cnames], dtype=bool)
            im_te = ~im_tr
            if np.any(im_tr) and np.any(im_te):
                m_in = _fit_ridge(X_tr[im_tr][:, decomp_cols], y_tr[im_tr], reg=4.0)
                inner_resids.extend(np.abs(y_tr[im_te] - _pred_ridge(X_tr[im_te][:, decomp_cols], m_in)).tolist())
        q90_lodo = float(np.quantile(inner_resids, 0.90)) if inner_resids else float(np.quantile(np.abs(y_tr - _pred_ridge(X_tr[:, decomp_cols], ridge_calib)), 0.90))

        paths, gids, sfn, _, h_ag = cell_data[held_cname]
        idx_pool = list(range(len(paths)))
        n_p = min(25, max(10, len(paths) // 4))

        cell_rows: dict[str, Any] = {}
        for tau in (0.50, 0.6368, 0.72):
            tau_truths, tau_ana, tau_cal, tau_pm, tau_ag, tau_sm = [], [], [], [], [], []
            tau_halfw = []
            res_248_obs = evaluate_5arm_paths(paths, sfn, (2, 4, 8), np.asarray([tau]), m=1.0, assert_exact=True)
            res_2468_tgt = evaluate_5arm_paths(paths, sfn, (2, 4, 6, 8), np.asarray([tau]), m=1.0, assert_exact=True)
            diff_248_vec = res_248_obs["vote_tok"][0] - res_248_obs["exact_tok"][0]
            diff_2468_vec = res_2468_tgt["vote_tok"][0] - res_2468_tgt["exact_tok"][0]
            full_vec = res_2468_tgt["full_tok"][0]

            for sp in range(20):
                perm = idx_pool.copy()
                rng_p2.shuffle(perm)
                p_idx = perm[:n_p]
                e_idx = perm[n_p:]
                true_y = 100.0 * float(np.sum(diff_2468_vec[e_idx])) / max(1.0, float(np.sum(full_vec[e_idx])))
                direct_248_p = 100.0 * float(np.sum(diff_248_vec[p_idx])) / max(1.0, float(np.sum(full_vec[p_idx])))
                pilot_ext = _extract_cell_features([paths[i] for i in p_idx], sfn, tau, (2, 4, 6, 8), prefix_observe_k=4, het_tier1_agree=h_ag)
                fx = pilot_ext["features"][None, :]
                pred_ana = float(pilot_ext["est_2468_analytic_pct"])
                pred_cal = float(_pred_ridge(fx[:, decomp_cols], ridge_calib)[0])
                pred_agr = float(_pred_ridge(fx[:, [0, 9]], ridge_agree)[0])

                tau_truths.append(true_y)
                tau_ana.append(pred_ana)
                tau_cal.append(pred_cal)
                tau_pm.append(direct_248_p)
                tau_ag.append(pred_agr)
                tau_sm.append(src_mean)
                # Conformal 90% PI combines LODO q90 residual with finite-pilot fluctuation
                se_p = 1.645 * (100.0 * float(np.std(diff_248_vec[p_idx] / np.maximum(1.0, full_vec[p_idx])))) / math.sqrt(max(1, n_p))
                tau_halfw.append(math.sqrt(q90_lodo ** 2 + se_p ** 2))

            yt = np.asarray(tau_truths)
            for lst, errs_all, hits_all in (
                (tau_ana, errs_analytic, hits_analytic),
                (tau_cal, errs_calib, hits_calib),
                (tau_pm, errs_pilot_mean, hits_pilot_mean),
                (tau_ag, errs_agree, hits_agree),
                (tau_sm, errs_src, hits_src),
            ):
                pr = np.asarray(lst)
                errs_all.extend(np.abs(yt - pr).tolist())
                for a_t, a_p in zip(yt.tolist(), pr.tolist()):
                    if abs(a_t) >= 0.2:
                        hits_all.append(1.0 if ((a_t > 0 and a_p > 0) or (a_t < 0 and a_p < 0)) else 0.0)
            pi90_cov_calib.extend([abs(yt[i] - tau_cal[i]) <= tau_halfw[i] for i in range(len(yt))])
            cell_rows[f"{tau:.4f}"] = {
                "true_cv_minus_cs_pct": round(float(np.mean(yt)), 2),
                "pred_analytic_pct": round(float(np.mean(tau_ana)), 2),
                "pred_decomp_calib_pct": round(float(np.mean(tau_cal)), 2),
                "pred_direct_248_pct": round(float(np.mean(tau_pm)), 2),
                "pred_agree_only_pct": round(float(np.mean(tau_ag)), 2),
                "mae_analytic_pp": round(float(np.mean(np.abs(yt - np.asarray(tau_ana)))), 2),
                "mae_decomp_calib_pp": round(float(np.mean(np.abs(yt - np.asarray(tau_cal)))), 2),
                "mae_direct_248_pp": round(float(np.mean(np.abs(yt - np.asarray(tau_pm)))), 2),
                "mae_agree_only_pp": round(float(np.mean(np.abs(yt - np.asarray(tau_ag)))), 2),
            }
        lodo_results[held_cname] = cell_rows

    p2_a_summary = {
        "n_cells": len(het_names),
        "n_pilot": 25,
        "predictors": {
            "Decomp_LODO_Calib (Ours)": {"sign_hit_pct": round(100.0 * float(np.mean(hits_calib)), 2), "mae_pp": round(float(np.mean(errs_calib)), 2), "pi90_cov_pct": round(100.0 * float(np.mean(pi90_cov_calib)), 2)},
            "Analytic_Decomp (0-Fit)": {"sign_hit_pct": round(100.0 * float(np.mean(hits_analytic)), 2), "mae_pp": round(float(np.mean(errs_analytic)), 2)},
            "Direct_Pilot_248Mean": {"sign_hit_pct": round(100.0 * float(np.mean(hits_pilot_mean)), 2), "mae_pp": round(float(np.mean(errs_pilot_mean)), 2)},
            "Agreement_Only": {"sign_hit_pct": round(100.0 * float(np.mean(hits_agree)), 2), "mae_pp": round(float(np.mean(errs_agree)), 2)},
            "Source_Domain_Mean": {"sign_hit_pct": round(100.0 * float(np.mean(hits_src)), 2), "mae_pp": round(float(np.mean(errs_src)), 2)},
        },
        "by_held_out_cohort": lodo_results,
    }

    # ------------------------------------------------------------------
    # P2-B: Pre-Deployment 3-Way Strategy Selector (Fixed-K8 vs Exact-Stop vs Full-PACT)
    # 7 cohorts (N=198..260, disjoint base domains + frozen200 sibling exclusion in LODO) across 54 realistic deployment regimes!
    # ------------------------------------------------------------------
    blind260 = _merge_blind260(cohorts["P1_Blind120"], cohorts["B1_New140"])
    fresh_dm250 = _build_pooled_math(cohorts, ("fresh2025", "BlindDeepMath-100", "Blind2026-90"))
    deploy_cohorts = [
        ("Hard-201", cohorts["Hard-201"]),
        ("frozen200", cohorts["frozen200"]),
        ("GPQA-Diamond", cohorts["GPQA-Diamond"]),
        ("BlindOmniCert-260", blind260),
        ("Fresh-DM250", fresh_dm250),
        ("DS_GLM_frozen200", cohorts["DS_GLM_frozen200"]),
        ("Llama_frozen200", cohorts["Llama_frozen200"]),
    ]

    scenarios = [
        (cr, ll, a, bf)
        for cr in (0.002, 0.02, 0.10)
        for ll in (0.0, 0.08)
        for a in (0.12, 0.15, 0.20)
        for bf in (0.65, 0.85, 1.25)
    ]

    cohort_scenarios_records: list[dict[str, Any]] = []
    for cname, ds in deploy_cohorts:
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        grid = _data_independent_fixed_grid(8.0 / 9.0, 40)
        res5 = evaluate_5arm_paths(paths, sfn, (2, 4, 8), grid, m=1.0, assert_exact=True)

        ranked_idx = sorted(range(len(paths)), key=lambda i: hashlib.sha256(f"{gids[i]}|p2b".encode()).hexdigest())
        p_idx = np.asarray(ranked_idx[:30], dtype=np.int64)
        rem_idx = np.asarray(ranked_idx[30:], dtype=np.int64)
        rem_cal_gids, _ = _split_group_ids_50_50([gids[i] for i in rem_idx])
        rc_set = set(rem_cal_gids)
        c_idx = np.asarray([i for i in rem_idx if gids[i] in rc_set], dtype=np.int64)
        e_idx = np.asarray([i for i in rem_idx if gids[i] not in rc_set], dtype=np.int64)

        pilot_paths = [paths[i] for i in p_idx]
        full_tok_e = float(np.mean(res5["full_tok"][0, e_idx]))
        full_tok_p = float(np.mean(res5["full_tok"][0, p_idx]))
        p_agr = float(np.mean([len({c for c in ensure_canonical_answers(seq[:2]) if c}) == 1 and all(c is not None for c in ensure_canonical_answers(seq[:2])) for seq in pilot_paths]))
        p_raw_acc_k4 = float(np.mean([compute_tpcs_support(seq[:4], [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in seq[:4]])[0]["majority_correct"] for seq in pilot_paths]))

        arms_ev: dict[str, dict[float, dict[str, Any]]] = {}
        arms_k_end: dict[str, dict[float, np.ndarray]] = {}
        for aname, ak, ck, tk, kk in (
            ("Fixed_Full", "full_acc", "full_corr", "full_tok", None),
            ("Exact_Stop", "exact_acc", "exact_corr", "exact_tok", "exact_exit_k"),
            ("Full_PACT", "pact_acc", "pact_corr", "pact_tok", "pact_exit_k"),
        ):
            arms_ev[aname] = calibrate_and_eval_arm(
                res5[ak][:, c_idx], res5[ck][:, c_idx], res5[tk][:, c_idx],
                res5[ak][:, e_idx], res5[ck][:, e_idx], res5[tk][:, e_idx],
                (0.12, 0.15, 0.20), n_hypotheses=40, delta=LTT_DELTA, free_uncertified=True,
            )
            arms_k_end[aname] = {}
            for a in (0.12, 0.15, 0.20):
                ch = arms_ev[aname][a]["chosen_idx"]
                if ch < 0:
                    arms_k_end[aname][a] = np.zeros(len(e_idx), dtype=np.float64)
                elif kk is None:
                    arms_k_end[aname][a] = np.full(len(e_idx), 8.0, dtype=np.float64)
                else:
                    arms_k_end[aname][a] = res5[kk][ch, e_idx]

        def _pilot_arm_obs(
            cr_v: float,
            ll_v: float,
            a_v: float,
            bf_v: float,
            *,
            _res5=res5,
            _p_idx=p_idx,
            _full_tok_p=full_tok_p,
        ) -> tuple[str, dict[str, dict[str, float]]]:
            best_arm, best_u_p = "Exact_Stop", -1e9
            per_arm: dict[str, dict[str, float]] = {}
            for aname, ak, ck, tk, kk in (
                ("Fixed_Full", "full_acc", "full_corr", "full_tok", None),
                ("Exact_Stop", "exact_acc", "exact_corr", "exact_tok", "exact_exit_k"),
                ("Full_PACT", "pact_acc", "pact_corr", "pact_tok", "pact_exit_k"),
            ):
                na_p = np.sum(_res5[ak][:, _p_idx], axis=1)
                ne_p = np.sum(_res5[ak][:, _p_idx] & (~_res5[ck][:, _p_idx]), axis=1)
                r_p = np.where(na_p > 0, ne_p / np.maximum(1, na_p), 1.0)
                c_p = np.mean(_res5[tk][:, _p_idx], axis=1)
                valid_p = np.flatnonzero((na_p > 0) & (r_p <= a_v))
                if len(valid_p) == 0:
                    u_p = -1e6
                    per_arm[aname] = {"p_c100": 0.0, "p_cost": 1.0 + cr_v}
                else:
                    b_i = max(valid_p.tolist(), key=lambda idx: (int(na_p[idx]), -float(c_p[idx])))
                    kv = np.full(len(_p_idx), 8.0) if kk is None else _res5[kk][b_i, _p_idx]
                    p_c100 = 100.0 * float(np.mean(_res5[ak][b_i, _p_idx] & _res5[ck][b_i, _p_idx]))
                    fake_ev = {"certified": True, "mean_tok": float(c_p[b_i]), "conditional_risk": float(r_p[b_i]), "correct_per_100": p_c100}
                    du = _deployment_utility(fake_ev, aname == "Fixed_Full", kv, _full_tok_p, c_ratio=cr_v, lam_lat=ll_v, alpha=a_v, budget_frac=bf_v)
                    u_p = du["utility"]
                    per_arm[aname] = {"p_c100": p_c100, "p_cost": float(du["eff_cost"])}
                if u_p > best_u_p:
                    best_u_p, best_arm = u_p, aname
            return best_arm, per_arm

        idx63 = int(np.argmin(np.abs(grid - 0.6368)))
        p_ex_acc = float(np.mean(res5["exact_acc"][idx63, p_idx]))
        p_ex_err = int(np.sum(res5["exact_acc"][idx63, p_idx] & (~res5["exact_corr"][idx63, p_idx])))
        p_ex_n = int(np.sum(res5["exact_acc"][idx63, p_idx]))
        p_risk_sm = (p_ex_err + 0.5) / (p_ex_n + 2.0)
        p_ex_tok = float(np.mean(res5["exact_tok"][idx63, p_idx])) / max(1.0, full_tok_p)
        p_pa_tok = float(np.mean(res5["pact_tok"][idx63, p_idx])) / max(1.0, full_tok_p)
        p_extra = res5["pact_acc"][idx63, p_idx] & (~res5["exact_acc"][idx63, p_idx])
        p_extra_err = int(np.sum(p_extra & (~res5["pact_corr"][idx63, p_idx])))
        n_cal_cnt = len(c_idx)
        n_arr_p = np.arange(1, n_cal_cnt + 1)

        def _est_power(
            al: float,
            *,
            _n_arr_p=n_arr_p,
            _n_cal=n_cal_cnt,
            _p_acc=p_ex_acc,
            _p_r=p_risk_sm,
        ) -> float:
            u = LTT_DELTA / 40.0
            cut = binom.ppf(u, _n_arr_p, al)
            cut -= binom.cdf(cut, _n_arr_p, al) > u
            return float(binom.pmf(_n_arr_p, _n_cal, max(0.05, _p_acc)) @ binom.cdf(cut, _n_arr_p, _p_r))

        for cr, ll, a, bf in scenarios:
            utils = {}
            for aname in ("Fixed_Full", "Exact_Stop", "Full_PACT"):
                utils[aname] = _deployment_utility(
                    arms_ev[aname][a], aname == "Fixed_Full", arms_k_end[aname][a], full_tok_e,
                    c_ratio=cr, lam_lat=ll, alpha=a, budget_frac=bf,
                )
            pilot_winner, p_arm_stats = _pilot_arm_obs(cr, ll, a, bf)
            best_u = max(u["utility"] for u in utils.values())
            oracle_arm = max(("Fixed_Full", "Exact_Stop", "Full_PACT"), key=lambda k: utils[k]["utility"])

            feat = np.asarray(
                [
                    p_agr,
                    p_raw_acc_k4,
                    p_ex_acc,
                    p_ex_tok,
                    p_pa_tok,
                    p_ex_tok - p_pa_tok,
                    float(p_extra_err / 30.0),
                    _est_power(a),
                    float(cr),
                    float(ll),
                    float(a),
                    float(bf),
                    float(len(c_idx) / 100.0),
                    p_arm_stats["Fixed_Full"]["p_c100"],
                    p_arm_stats["Exact_Stop"]["p_c100"],
                    p_arm_stats["Full_PACT"]["p_c100"],
                    p_arm_stats["Fixed_Full"]["p_cost"],
                    p_arm_stats["Exact_Stop"]["p_cost"],
                    p_arm_stats["Full_PACT"]["p_cost"],
                ],
                dtype=np.float64,
            )
            cohort_scenarios_records.append(
                {
                    "cohort": cname,
                    "feat": feat,
                    "utils": utils,
                    "oracle_arm": oracle_arm,
                    "best_u": float(best_u),
                    "pilot_winner": pilot_winner,
                    "p_agr": p_agr,
                    "bf": bf,
                    "cr": cr,
                }
            )

    # Leave-One-Cohort-Out Two-Head Structured Predictor:
    # Smooth regression for eff_cost(arm) & c100(arm) separately -> conservative budget feasibility filter!
    arm_names = ("Fixed_Full", "Exact_Stop", "Full_PACT")
    eval_selectors: dict[str, list[dict[str, float]]] = {
        nm: [] for nm in ("PACT_StructuredSelector (Ours)", "Direct_Pilot_Winner", "Always_Full_PACT", "Always_Exact_Stop", "Always_Fixed_Full", "Agreement_Heuristic")
    }
    by_cohort_p2b: dict[str, Any] = {}

    for cname, _ in deploy_cohorts:
        tr_recs = [r for r in cohort_scenarios_records if r["cohort"] != cname and not ("frozen200" in cname and "frozen200" in r["cohort"])]
        te_recs = [r for r in cohort_scenarios_records if r["cohort"] == cname]
        X_tr = np.vstack([r["feat"] for r in tr_recs])
        X_te = np.vstack([r["feat"] for r in te_recs])

        # Low-dimensional (3-feature) physically aligned models per arm to avoid cross-cohort overfitting:
        #   cost feature: [p_cost_arm, cr, ll]  (cols 16+arm_i, 8, 9)
        #   c100 feature: [p_c100_arm, est_power, alpha, agreement]  (cols 13+arm_i, 7, 10, 0)
        #   ovh feature:  [cr, ll] (cols 8, 9)
        cost_models, c100_models, ovh_models, cost_margins = {}, {}, {}, {}
        for arm_i, aname in enumerate(arm_names):
            cost_cols = [16 + arm_i, 8, 9]
            c100_cols = [13 + arm_i, 7, 10, 0]
            ovh_cols = [8, 9]
            cert_mask = np.asarray([r["utils"][aname]["certified"] for r in tr_recs], dtype=bool)
            Xc = X_tr[cert_mask][:, cost_cols] if np.sum(cert_mask) >= 10 else X_tr[:, cost_cols]
            yc_cost = np.asarray([r["utils"][aname]["eff_cost"] for r, ok in zip(tr_recs, cert_mask) if ok or np.sum(cert_mask) < 10], dtype=np.float64)
            yc_c100 = np.asarray([r["utils"][aname]["c100"] for r in tr_recs], dtype=np.float64)
            yc_ovh = np.asarray([15.0 * max(0.0, r["utils"][aname]["eff_cost"] - 0.5) for r in tr_recs], dtype=np.float64)
            cm = _fit_ridge(Xc, yc_cost, reg=3.0)
            cost_models[aname] = (cm, cost_cols)
            cost_margins[aname] = float(np.quantile(np.maximum(0.0, yc_cost - _pred_ridge(Xc, cm)), 0.80))
            c100_models[aname] = (_fit_ridge(X_tr[:, c100_cols], yc_c100, reg=3.0), c100_cols)
            ovh_models[aname] = (_fit_ridge(X_tr[:, ovh_cols], yc_ovh, reg=3.0), ovh_cols)

        pred_cost = {an: _pred_ridge(X_te[:, cost_models[an][1]], cost_models[an][0]) for an in arm_names}
        pred_c100 = {an: _pred_ridge(X_te[:, c100_models[an][1]], c100_models[an][0]) for an in arm_names}
        pred_ovh = {an: _pred_ridge(X_te[:, ovh_models[an][1]], ovh_models[an][0]) for an in arm_names}

        coh_picks: dict[str, list[dict[str, float]]] = collections.defaultdict(list)
        for i, rec in enumerate(te_recs):
            bf = rec["bf"]
            feasible = [an for an in arm_names if float(pred_cost[an][i]) + cost_margins[an] <= bf]
            if not feasible:
                feasible = [an for an in arm_names if float(pred_cost[an][i]) <= bf]
            if feasible:
                meta_pick = max(feasible, key=lambda an: float(pred_c100[an][i]) - 0.1 * float(pred_ovh[an][i]))
            else:
                meta_pick = min(arm_names, key=lambda an: float(pred_cost[an][i]))
            agr_pick = "Full_PACT" if (rec["bf"] < 0.85 or rec["p_agr"] >= 0.35) else "Exact_Stop"
            picks = {
                "PACT_StructuredSelector (Ours)": meta_pick,
                "Direct_Pilot_Winner": rec["pilot_winner"],
                "Always_Full_PACT": "Full_PACT",
                "Always_Exact_Stop": "Exact_Stop",
                "Always_Fixed_Full": "Fixed_Full",
                "Agreement_Heuristic": agr_pick,
            }
            for sname, chosen_arm in picks.items():
                u_info = rec["utils"][chosen_arm]
                # Measure readable CorrectPer100 regret vs oracle feasible utility (if both within budget, delta c100; if overrun budget, record overrun!)
                oracle_c100 = rec["utils"][rec["oracle_arm"]]["c100"] if rec["utils"][rec["oracle_arm"]]["budget_ok"] else 0.0
                got_c100 = u_info["c100"] if u_info["budget_ok"] else 0.0
                regret_c100 = max(0.0, oracle_c100 - got_c100)
                row = {
                    "match": 1.0 if chosen_arm == rec["oracle_arm"] else 0.0,
                    "regret_c100": float(regret_c100),
                    "budget_overrun": 0.0 if u_info["budget_ok"] else 1.0,
                    "risk_violation": 0.0 if u_info["risk_ok_strict"] else 1.0,
                    "got_c100": float(got_c100),
                }
                eval_selectors[sname].append(row)
                coh_picks[sname].append(row)

        by_cohort_p2b[cname] = {
            sname: {
                "top1_match_pct": round(100.0 * float(np.mean([x["match"] for x in rs])), 2),
                "mean_feasible_c100": round(float(np.mean([x["got_c100"] for x in rs])), 2),
                "regret_c100_pp": round(float(np.mean([x["regret_c100"] for x in rs])), 2),
                "budget_overrun_pct": round(100.0 * float(np.mean([x["budget_overrun"] for x in rs])), 2),
                "risk_violation_pct": round(100.0 * float(np.mean([x["risk_violation"] for x in rs])), 2),
            }
            for sname, rs in coh_picks.items()
        }

    p2_b_summary = {
        "n_cohorts": len(deploy_cohorts),
        "n_scenarios_total": len(cohort_scenarios_records),
        "overall_selectors": {
            sname: {
                "top1_match_pct": round(100.0 * float(np.mean([x["match"] for x in rs])), 2),
                "mean_feasible_c100": round(float(np.mean([x["got_c100"] for x in rs])), 2),
                "regret_c100_pp": round(float(np.mean([x["regret_c100"] for x in rs])), 2),
                "budget_overrun_pct": round(100.0 * float(np.mean([x["budget_overrun"] for x in rs])), 2),
                "risk_violation_pct": round(100.0 * float(np.mean([x["risk_violation"] for x in rs])), 2),
            }
            for sname, rs in eval_selectors.items()
        },
        "by_held_out_cohort": by_cohort_p2b,
    }

    return {"p2_a_cost_decomposition_predictor": p2_a_summary, "p2_b_deployment_3way_selector": p2_b_summary}
