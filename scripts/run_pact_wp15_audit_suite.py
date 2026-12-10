"""WP-15 Phase A offline P0 audit suite (0 GPU / 0 API):
- A1: Separate Stop-Loss (`stoploss_t1`/`stoploss_t2`) from Abstain & split `accept_fc_esr` vs `stoploss_rate`.
- A2: Proposition 1 bidirectional VoI decomposition P(W->R) vs P(R->W) with `n_unique_problems` & cluster 95% CIs,
      plus Proposition 2 Stop-Loss trade-off rho = Delta_A_loss / Delta_C_save.
- A3: Matched-budget Random Stop-Loss control (5 seeds + paired cluster bootstrap).
- A4: Same-protocol one-sided `PACT_1Pass` threshold sweep (tau=0.1..0.8) + consensus stop-loss + Pareto frontier audit.
- A5: Strictly causal `StreamingLogitZAligner` (zero unobserved-trace leakage) + one-sided downward-shift guard.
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
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.pact import (
    PactRoutingConfig,
    StreamingLogitZAligner,
    analyze_early_stop_mechanism,
    compute_false_consensus_early_stop_metrics,
    compute_tpcs_support,
    ensure_canonical_answers,
    evaluate_modelswitch,
    paired_cluster_bootstrap_selective,
    route_2x2_ablation,
    route_prefix_causal,
)
from scripts.eval_wp14_blind import BLIND90_DIR, DM100_DIR, _load_bundle_dataset
from scripts.run_pact_phase3_suite import (
    _compute_e2e_fields,
    _gen_par_esc,
    _gen_par_modelswitch,
    _gen_par_pact,
    _has_valid_correct,
    _load_rf_artifacts,
    _prefix_traces_for_pact_tier,
    _timing_constants,
)
from scripts.run_pact_upgrade_suite import _load_all_datasets, _run_esc_causal, _score_fn_from_map, _summarize_selective_draws

OUT_DIR = REPO_ROOT / "results" / "pact_wp15_audit"
LOCK_PATH = DM100_DIR / "preregistration_lock.json"
ALL_7_DATASETS = (
    "Hard-201",
    "BlindDeepMath-100",
    "BeyondAIME-100",
    "frozen200",
    "DS_GLM_frozen200",
    "GPQA-Diamond",
    "Blind2026-90",
)
CORE_5_DATASETS = ("Hard-201", "BeyondAIME-100", "BlindDeepMath-100", "frozen200", "GPQA-Diamond")


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _valid_trace_scores(ds: dict[str, Any]) -> list[float]:
    smap = ds["wmaps"]["p_adapt"]
    out: list[float] = []
    seen: set[str] = set()
    for cohort_map in (ds["fam_a"], ds["fam_b"]):
        for pid in ds["pids"]:
            for t in cohort_map[pid][:4]:
                tk = str(t["trace_key"])
                if tk in seen or t.get("skip_prm") or t.get("is_length_truncated"):
                    continue
                seen.add(tk)
                out.append(float(smap.get(tk, 0.0)))
    return out


def _group_bootstrap_weights(ds: dict[str, Any], *, n_boot: int, seed: int) -> tuple[list[str], dict[str, int], np.ndarray]:
    gids_unique = sorted({str(ds["fam_a"][pid][0]["question_group_id"]) for pid in ds["pids"]})
    gid_to_idx = {g: i for i, g in enumerate(gids_unique)}
    n_groups = len(gids_unique)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w_counts = np.zeros((n_boot, n_groups), dtype=np.int64)
    for bi in range(n_boot):
        w_counts[bi] = np.bincount(idx_mat[bi], minlength=n_groups)
    return gids_unique, gid_to_idx, w_counts


def _ci95_from_boot(arr: np.ndarray, *, digits: int = 4) -> dict[str, Any]:
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {"ci95": None, "valid_boot_frac": 0.0}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {
        "ci95": [round(float(lo), digits), round(float(hi), digits)],
        "valid_boot_frac": round(float(len(finite) / len(arr)), 4),
    }


def _route_consensus_k2_accept_k4_stop(
    a_k4: list[dict[str, Any]],
    b_k4: list[dict[str, Any]],
    sfn: Callable[[dict[str, Any]], float],
) -> tuple[Any, list[dict[str, Any]]]:
    """No-verifier baseline: accept at K=2 if valid canonical answers agree, else stop-loss at K=4."""
    pair = [a_k4[0], b_k4[0]]
    c0, c1 = ensure_canonical_answers(pair)
    ok0 = (not pair[0].get("is_length_truncated")) and (c0 is not None) and (not pair[0].get("skip_prm"))
    ok1 = (not pair[1].get("is_length_truncated")) and (c1 is not None) and (not pair[1].get("skip_prm"))
    if ok0 and ok1 and c0 == c1:
        used = pair
        tier = 1
        state = "accept_t1"
    else:
        used = a_k4[:2] + b_k4[:2]
        tier = 2
        state = "stoploss_t2"
    ws = [0.0 if t.get("skip_prm") else float(sfn(t)) for t in used]
    res, conf = compute_tpcs_support(used, ws, variant="full_tpcs")
    ref = used[0]
    from ricl_experiment.pact.router import PactResult

    pr = PactResult(
        problem_id=str(ref["problem_id"]),
        question_group_id=str(ref["question_group_id"]),
        selected_answer=res["majority_answer"],
        has_answer=res["majority_answer"] is not None,
        correct=bool(res["majority_correct"]),
        confidence=float(conf),
        exit_tier=tier,
        k_used=len(used),
        total_tokens=sum(int(t["total_tokens"]) for t in used),
        exit_state=state,
    )
    return pr, used


def _split_accept_stoploss_metrics(
    items: list[TrustworthyItem],
    states: list[str],
) -> dict[str, Any]:
    """Separate true early-accept error rate from Stop-Loss rate and Stop-Loss error rate (Audit A1)."""
    n = max(1, len(items))
    n_acc = 0
    n_acc_err = 0
    n_sl = 0
    n_sl_err = 0
    for it, st in zip(items, states):
        is_ok = bool(it.has_answer and it.correct)
        if st in ("accept_t1", "accept_t2"):
            n_acc += 1
            if not is_ok:
                n_acc_err += 1
        elif st in ("stoploss_t1", "stoploss_t2"):
            n_sl += 1
            if not is_ok:
                n_sl_err += 1
    return {
        "accept_rate": round(n_acc / n, 4),
        "accept_fc_esr": round(n_acc_err / n, 5),
        "accept_error_rate": round((n_acc_err / n_acc) if n_acc > 0 else 0.0, 4),
        "stoploss_rate": round(n_sl / n, 4),
        "stoploss_error_rate": round((n_sl_err / n_sl) if n_sl > 0 else 0.0, 4),
    }


def _eval_specs_on_dataset(
    ds: dict[str, Any],
    specs: list[dict[str, Any]],
    *,
    ver_ms_per_trace: float,
    ms_w: tuple[float, float],
    n_perms: int,
    seed: int,
    q_cond_map: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[TrustworthyItem]], dict[str, list[str]]]:
    pids = ds["pids"]
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])
    has_gen_lat = all("latency_s" in t for p in pids for t in (fam_a[p][:4] + fam_b[p][:4]))

    n_sp = len(specs)
    acc_items: list[list[TrustworthyItem]] = [[] for _ in range(n_sp)]
    acc_ks: list[list[int]] = [[] for _ in range(n_sp)]
    acc_es: list[list[bool]] = [[] for _ in range(n_sp)]
    acc_states: list[list[str]] = [[] for _ in range(n_sp)]
    acc_ptok: list[list[int]] = [[] for _ in range(n_sp)]
    acc_otok: list[list[int]] = [[] for _ in range(n_sp)]
    acc_gser: list[list[float]] = [[] for _ in range(n_sp)]
    acc_gpar: list[list[float]] = [[] for _ in range(n_sp)]
    acc_vsc: list[list[int]] = [[] for _ in range(n_sp)]
    acc_vms: list[list[float]] = [[] for _ in range(n_sp)]

    sl_rngs: dict[int, random.Random] = {
        idx: random.Random(int(sp["sl_seed"]))
        for idx, sp in enumerate(specs)
        if sp["kind"] == "random_stoploss"
    }

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]

            for idx, sp in enumerate(specs):
                sk = sp["kind"]
                if sk == "pact":
                    pr = route_prefix_causal(a_k4, b_k4, sfn_adapt, sp["cfg"])
                    used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                        pr.has_answer,
                        pr.correct,
                        pr.confidence,
                        pr.k_used,
                        pr.total_tokens,
                        (pr.exit_tier < 3),
                        pr.exit_state,
                    )
                    g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                elif sk == "random_stoploss":
                    pr_base = route_prefix_causal(a_k4, b_k4, sfn_adapt, PactRoutingConfig())
                    if pr_base.exit_tier == 3:
                        q_stop = float((q_cond_map or {}).get(sp.get("q_key", "default"), 0.0))
                        if sl_rngs[idx].random() < q_stop:
                            used = a_k4[:2] + b_k4[:2]
                            ws = [0.0 if t.get("skip_prm") else float(sfn_adapt(t)) for t in used]
                            rf, cf = compute_tpcs_support(used, ws, variant="full_tpcs")
                            has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                                (rf["majority_answer"] is not None),
                                bool(rf["majority_correct"]),
                                float(cf),
                                4,
                                sum(int(t["total_tokens"]) for t in used),
                                True,
                                "stoploss_t2",
                            )
                        else:
                            used = a_k4 + b_k4
                            has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                                pr_base.has_answer,
                                pr_base.correct,
                                pr_base.confidence,
                                pr_base.k_used,
                                pr_base.total_tokens,
                                False,
                                "full_t3",
                            )
                    else:
                        used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr_base.exit_tier)
                        has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                            pr_base.has_answer,
                            pr_base.correct,
                            pr_base.confidence,
                            pr_base.k_used,
                            pr_base.total_tokens,
                            True,
                            pr_base.exit_state,
                        )
                    g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                elif sk == "consensus_k2_k4":
                    pr, used = _route_consensus_k2_accept_k4_stop(a_k4, b_k4, sfn_adapt)
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                        pr.has_answer,
                        pr.correct,
                        pr.confidence,
                        pr.k_used,
                        pr.total_tokens,
                        True,
                        pr.exit_state,
                    )
                    g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                elif sk == "ablate_b":
                    pr = route_2x2_ablation(a_k4, b_k4, sfn_adapt, use_verifier_gate=False, use_verifier_vote=True, support_variant="full_tpcs")
                    used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                        pr.has_answer,
                        pr.correct,
                        pr.confidence,
                        pr.k_used,
                        pr.total_tokens,
                        (pr.exit_tier < 3),
                        pr.exit_state,
                    )
                    g_par = _gen_par_pact(used, a_k4, b_k4) if has_gen_lat else 0.0
                elif sk == "fixed_k":
                    k_half = int(sp["k_per_fam"])
                    used = a_k4[:k_half] + b_k4[:k_half]
                    ws = [0.0 if t.get("skip_prm") else float(sfn_adapt(t)) for t in used]
                    rf, cf = compute_tpcs_support(used, ws, variant="full_tpcs")
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                        (rf["majority_answer"] is not None),
                        bool(rf["majority_correct"]),
                        float(cf),
                        len(used),
                        sum(int(t["total_tokens"]) for t in used),
                        False,
                        f"fixed_k{len(used)}",
                    )
                    g_par = max(float(t["latency_s"]) for t in used) if has_gen_lat else 0.0
                elif sk == "esc":
                    used = _run_esc_causal(interleaved, window=2)
                    rb, cb = compute_tpcs_support(used, None, variant="filter_unweighted_k")
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                        (rb["majority_answer"] is not None),
                        bool(rb["majority_correct"]),
                        float(cb),
                        len(used),
                        sum(int(t["total_tokens"]) for t in used),
                        (len(used) < 8),
                        "esc",
                    )
                    g_par = _gen_par_esc(used, 2) if has_gen_lat else 0.0
                elif sk == "ms_weighted":
                    mr = evaluate_modelswitch(
                        a_k4, b_k4, consistency_threshold=0.75, k_first=2, k_second=4, order="a_then_b", aggregation="weighted_ms", external_weights=ms_w
                    )
                    s1, s2 = mr["stage_sizes"]
                    used = a_k4[:s1] + (b_k4[:s2] if s2 > 0 else [])
                    has_a, corr, conf, k_u, tot_t, es_f, st_s = (
                        mr["has_answer"],
                        mr["correct"],
                        mr["confidence"],
                        mr["k_used"],
                        mr["total_tokens"],
                        mr["early_stopped"],
                        "ms",
                    )
                    g_par = _gen_par_modelswitch(a_k4, b_k4, "a_then_b", s1, s2) if has_gen_lat else 0.0
                else:
                    raise ValueError(f"Unknown spec kind {sk!r}")

                acc_items[idx].append(TrustworthyItem(pid, gid, sp["config"], has_a, corr, conf, tot_t))
                acc_ks[idx].append(k_u)
                acc_es[idx].append(es_f)
                acc_states[idx].append(st_s)
                if has_gen_lat:
                    acc_ptok[idx].append(sum(int(t.get("prompt_tokens", 0)) for t in used))
                    acc_otok[idx].append(sum(int(t.get("output_tokens", 0)) for t in used))
                    acc_gser[idx].append(sum(float(t["latency_s"]) for t in used))
                    acc_gpar[idx].append(g_par)
                if sp["passes"] == 0:
                    acc_vsc[idx].append(0)
                    acc_vms[idx].append(0.0)
                else:
                    sc_cnt = sum(1 for t in used if not t.get("skip_prm") and not t.get("is_length_truncated"))
                    acc_vsc[idx].append(sc_cnt)
                    acc_vms[idx].append(sc_cnt * ver_ms_per_trace)

    rows: list[dict[str, Any]] = []
    items_by_cfg: dict[str, list[TrustworthyItem]] = {}
    states_by_cfg: dict[str, list[str]] = {}
    for idx, sp in enumerate(specs):
        its = acc_items[idx]
        sts = acc_states[idx]
        s = _summarize_selective_draws(its, acc_ks[idx], len(pids), n_perms)
        s.update(compute_false_consensus_early_stop_metrics(its, acc_es[idx]))
        s.update(_split_accept_stoploss_metrics(its, sts))
        s.update(
            _compute_e2e_fields(
                avg_tok=s["avg_tok"],
                prompt_toks=acc_ptok[idx],
                output_toks=acc_otok[idx],
                gen_serial_list=acc_gser[idx],
                gen_parallel_list=acc_gpar[idx],
                ver_scored_counts=acc_vsc[idx],
                ver_gpu_ms_list=acc_vms[idx],
                ver_passes_per_trace=sp["passes"],
                has_gen_latency=has_gen_lat,
            )
        )
        st_cnt = collections.Counter(sts)
        tot_n = max(1, len(sts))
        s["exit_state_rates"] = {k: round(st_cnt.get(k, 0) / tot_n, 4) for k in ("accept_t1", "stoploss_t1", "accept_t2", "stoploss_t2", "full_t3")}
        s["family"] = sp["family"]
        s["config"] = sp["config"]
        rows.append(s)
        items_by_cfg[sp["config"]] = its
        states_by_cfg[sp["config"]] = sts
    return rows, items_by_cfg, states_by_cfg


def _module_a1_a2_voi_and_rho(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """A1+A2: Proposition 1 bidirectional VoI decomposition with n_unique_problems & cluster CIs,
    plus Proposition 2 Stop-Loss trade-off rho across all 7 datasets."""
    bins = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001))
    voi_out: dict[str, Any] = {}

    for ds_name in CORE_5_DATASETS:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        gids_unique, gid_to_idx, w_counts = _group_bootstrap_weights(ds, n_boot=n_boot, seed=seed)
        n_groups = len(gids_unique)

        rng = random.Random(seed)
        records: list[dict[str, Any]] = []
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                res_base = route_prefix_causal(a_k4, b_k4, sfn, PactRoutingConfig())
                if res_base.exit_tier < 3:
                    continue

                k4_pool = a_k4[:2] + b_k4[:2]
                k4_canons = ensure_canonical_answers(k4_pool)
                valid_sc = [
                    float(sfn(t))
                    for t, c in zip(k4_pool, k4_canons)
                    if (not t.get("is_length_truncated")) and (not t.get("skip_prm")) and (c is not None)
                ]
                max_v4 = max(valid_sc) if valid_sc else 0.0
                ws4 = [0.0 if (t.get("skip_prm") or t.get("is_length_truncated")) else float(sfn(t)) for t in k4_pool]
                r_k4, _ = compute_tpcs_support(k4_pool, ws4, variant="full_tpcs")
                k4_corr = int(bool(r_k4["majority_answer"] is not None and r_k4["majority_correct"]))
                k8_corr = int(bool(res_base.has_answer and res_base.correct))
                irrec = 0 if _has_valid_correct(a_k4 + b_k4) else 1
                extra_tok = sum(int(t["total_tokens"]) for t in (a_k4[2:4] + b_k4[2:4]))
                records.append(
                    {
                        "pid": pid,
                        "gid": str(a_k4[0]["question_group_id"]),
                        "max_v4": max_v4,
                        "k4_corr": k4_corr,
                        "k8_corr": k8_corr,
                        "w_to_r": int(k4_corr == 0 and k8_corr == 1),
                        "r_to_w": int(k4_corr == 1 and k8_corr == 0),
                        "irrec": irrec,
                        "extra_tok": extra_tok,
                    }
                )

        n_esc = len(records)
        all_slices: list[tuple[str, list[dict[str, Any]]]] = []
        for lo, hi in bins:
            lbl = f"[{lo:.1f},{min(1.0, hi):.1f}]" if hi > 1.0 else f"[{lo:.1f},{hi:.1f})"
            all_slices.append((lbl, [r for r in records if lo <= r["max_v4"] < hi]))
        all_slices.append(("All_Escalated", records))

        rows: list[dict[str, Any]] = []
        for lbl, sub in all_slices:
            n_b = len(sub)
            if n_b == 0:
                rows.append({"bin": lbl, "n_draws": 0, "n_unique_problems": 0, "n_unique_groups": 0})
                continue
            uniq_p = len({r["pid"] for r in sub})
            uniq_g = len({r["gid"] for r in sub})
            p_wr = sum(r["w_to_r"] for r in sub) / n_b
            p_rw = sum(r["r_to_w"] for r in sub) / n_b
            net_g = p_wr - p_rw
            irrec_r = sum(r["irrec"] for r in sub) / n_b
            k4_acc = sum(r["k4_corr"] for r in sub) / n_b
            k8_acc = sum(r["k8_corr"] for r in sub) / n_b
            ex_tok = sum(r["extra_tok"] for r in sub) / n_b

            # Cluster bootstrap across ALL dataset groups
            n_g_vec = np.zeros(n_groups, dtype=np.float64)
            wr_vec = np.zeros(n_groups, dtype=np.float64)
            rw_vec = np.zeros(n_groups, dtype=np.float64)
            irr_vec = np.zeros(n_groups, dtype=np.float64)
            for r in sub:
                gi = gid_to_idx[r["gid"]]
                n_g_vec[gi] += 1.0
                wr_vec[gi] += float(r["w_to_r"])
                rw_vec[gi] += float(r["r_to_w"])
                irr_vec[gi] += float(r["irrec"])

            denom_b = w_counts @ n_g_vec
            with np.errstate(divide="ignore", invalid="ignore"):
                wr_b = np.where(denom_b > 0, (w_counts @ wr_vec) / denom_b, np.nan)
                rw_b = np.where(denom_b > 0, (w_counts @ rw_vec) / denom_b, np.nan)
                net_b = wr_b - rw_b
                irr_b = np.where(denom_b > 0, (w_counts @ irr_vec) / denom_b, np.nan)

            rows.append(
                {
                    "bin": lbl,
                    "n_draws": n_b,
                    "n_unique_problems": uniq_p,
                    "n_unique_groups": uniq_g,
                    "share_of_escalated": round(n_b / max(1, n_esc), 4),
                    "p_w_to_r": round(p_wr, 4),
                    "p_w_to_r_ci95": _ci95_from_boot(wr_b)["ci95"],
                    "p_r_to_w": round(p_rw, 4),
                    "p_r_to_w_ci95": _ci95_from_boot(rw_b)["ci95"],
                    "net_gain": round(net_g, 4),
                    "net_gain_ci95": _ci95_from_boot(net_b)["ci95"],
                    "irrecoverable_rate": round(irrec_r, 4),
                    "irrecoverable_ci95": _ci95_from_boot(irr_b)["ci95"],
                    "valid_boot_frac": _ci95_from_boot(net_b)["valid_boot_frac"],
                    "k4_acc": round(k4_acc, 4),
                    "k8_acc": round(k8_acc, 4),
                    "extra_tok_per_draw": round(ex_tok, 1),
                    "extra_tok_per_net_flip": round(ex_tok / net_g, 1) if net_g > 1e-6 else None,
                }
            )
        voi_out[ds_name] = {
            "n_problems": len(pids),
            "n_groups": n_groups,
            "n_escalated_draws": n_esc,
            "bins": rows,
        }

    # Part 2: Proposition 2 Stop-Loss trade-off rho across all 7 datasets
    cfg_1p = PactRoutingConfig()
    cfg_sl = PactRoutingConfig(tier2_abort_tau=0.50)
    rho_out: dict[str, Any] = {}
    for ds_name in ALL_7_DATASETS:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        gids_unique, gid_to_idx, w_counts = _group_bootstrap_weights(ds, n_boot=n_boot, seed=seed)
        n_groups = len(gids_unique)

        n_vec = np.zeros(n_groups, dtype=np.float64)
        b_vec = np.zeros(n_groups, dtype=np.float64)
        csave_vec = np.zeros(n_groups, dtype=np.float64)
        aloss_vec = np.zeros(n_groups, dtype=np.float64)

        n_tot = 0
        n_b = 0
        n_wr_b = 0
        n_rw_b = 0
        items_1p: list[TrustworthyItem] = []
        states_1p: list[str] = []
        items_sl: list[TrustworthyItem] = []
        states_sl: list[str] = []

        rng = random.Random(seed)
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])
                gi = gid_to_idx[gid]
                r1 = route_prefix_causal(a_k4, b_k4, sfn, cfg_1p)
                r2 = route_prefix_causal(a_k4, b_k4, sfn, cfg_sl)

                items_1p.append(TrustworthyItem(pid, gid, "1p", r1.has_answer, r1.correct, r1.confidence, r1.total_tokens))
                states_1p.append(r1.exit_state)
                items_sl.append(TrustworthyItem(pid, gid, "sl", r2.has_answer, r2.correct, r2.confidence, r2.total_tokens))
                states_sl.append(r2.exit_state)

                n_tot += 1
                n_vec[gi] += 1.0
                if r2.exit_state == "stoploss_t2":
                    n_b += 1
                    b_vec[gi] += 1.0
                    c_save = float(r1.total_tokens - r2.total_tokens)
                    y_1p = 1.0 if (r1.has_answer and r1.correct) else 0.0
                    y_sl = 1.0 if (r2.has_answer and r2.correct) else 0.0
                    a_loss = y_1p - y_sl
                    csave_vec[gi] += c_save
                    aloss_vec[gi] += a_loss
                    if y_sl < 0.5 and y_1p > 0.5:
                        n_wr_b += 1
                    elif y_sl > 0.5 and y_1p < 0.5:
                        n_rw_b += 1

        sl_rate = n_b / max(1, n_tot)
        dc_save = float(np.sum(csave_vec) / max(1, n_tot))
        da_loss = float(np.sum(aloss_vec) / max(1, n_tot))
        rho_val = (100.0 * da_loss) / (dc_save / 10000.0) if dc_save > 1.0 else None

        denom_all = w_counts @ n_vec
        sl_b = (w_counts @ b_vec) / np.maximum(1.0, denom_all)
        csave_b = (w_counts @ csave_vec) / np.maximum(1.0, denom_all)
        aloss_b = (w_counts @ aloss_vec) / np.maximum(1.0, denom_all)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho_b = np.where(csave_b > 1.0, (100.0 * aloss_b) / (csave_b / 10000.0), np.nan)

        m_1p = _split_accept_stoploss_metrics(items_1p, states_1p)
        m_sl = _split_accept_stoploss_metrics(items_sl, states_sl)
        rho_out[ds_name] = {
            "n_problems": len(pids),
            "n_groups": n_groups,
            "stoploss_draws": n_b,
            "stoploss_rate": round(sl_rate, 4),
            "stoploss_rate_ci95": _ci95_from_boot(sl_b)["ci95"],
            "delta_c_save_tok": round(dc_save, 1),
            "delta_c_save_tok_ci95": _ci95_from_boot(csave_b, digits=1)["ci95"],
            "delta_a_loss_pp": round(100.0 * da_loss, 3),
            "delta_a_loss_pp_ci95": _ci95_from_boot(100.0 * aloss_b, digits=3)["ci95"],
            "rho_pp_per_10k_tok": round(rho_val, 4) if rho_val is not None else None,
            "rho_pp_per_10k_tok_ci95": _ci95_from_boot(rho_b, digits=4)["ci95"],
            "p_w_to_r_given_B": round(n_wr_b / n_b, 4) if n_b > 0 else 0.0,
            "p_r_to_w_given_B": round(n_rw_b / n_b, 4) if n_b > 0 else 0.0,
            "pact_1pass_split": m_1p,
            "pact_stoploss_split": m_sl,
        }

    return {"voi_curve": voi_out, "stoploss_rho": rho_out}


def _module_a3_matched_random_stoploss(
    datasets: dict[str, dict[str, Any]],
    ver_ms_map: dict[str, float],
    ms_w: tuple[float, float],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """A3: Matched-Budget Random Stop-Loss control (5 random-stop seeds + paired cluster bootstrap)."""
    sl_seeds = [seed + 101 + i for i in range(5)]
    out: dict[str, Any] = {}

    for ds_name in ALL_7_DATASETS:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])

        # Measure exact conditional stop probability q_cond among Tier-2 escalated (non-accept) draws
        rng_q = random.Random(seed)
        n_tier2_nonaccept = 0
        n_t2_stopped = 0
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng_q.shuffle(a_tr)
                rng_q.shuffle(b_tr)
                r1 = route_prefix_causal(a_tr[:4], b_tr[:4], sfn, PactRoutingConfig())
                r2 = route_prefix_causal(a_tr[:4], b_tr[:4], sfn, PactRoutingConfig(tier2_abort_tau=0.50))
                if r1.exit_tier == 3:
                    n_tier2_nonaccept += 1
                    if r2.exit_state == "stoploss_t2":
                        n_t2_stopped += 1
        q_cond = n_t2_stopped / max(1, n_tier2_nonaccept)

        specs: list[dict[str, Any]] = [
            {"kind": "pact", "family": "PACT_1Pass", "config": "PACT_1Pass_t0.5", "cfg": PactRoutingConfig(), "passes": 1},
            {"kind": "pact", "family": "PACT_StopLoss_T2", "config": "PACT_StopLoss_T2_lo0.50", "cfg": PactRoutingConfig(tier2_abort_tau=0.50), "passes": 1},
        ]
        for s_i, sl_s in enumerate(sl_seeds):
            specs.append(
                {
                    "kind": "random_stoploss",
                    "family": "Random_StopLoss_Matched",
                    "config": f"Random_StopLoss_s{s_i}",
                    "passes": 1,
                    "sl_seed": sl_s,
                    "q_key": "default",
                }
            )

        rows, items_by_cfg, _ = _eval_specs_on_dataset(
            ds, specs, ver_ms_per_trace=ver_ms_map[ds_name], ms_w=ms_w, n_perms=n_perms, seed=seed, q_cond_map={"default": q_cond}
        )
        by_cfg = {r["config"]: r for r in rows}
        rand_rows = [by_cfg[f"Random_StopLoss_s{i}"] for i in range(len(sl_seeds))]
        row_1p = by_cfg["PACT_1Pass_t0.5"]
        row_sl = by_cfg["PACT_StopLoss_T2_lo0.50"]

        def _agg_rand(key: str) -> dict[str, float]:
            vals = [float(r[key]) for r in rand_rows]
            return {"mean": round(float(np.mean(vals)), 5), "min": round(float(np.min(vals)), 5), "max": round(float(np.max(vals)), 5)}

        rand_r80 = [float(r["risk_at_coverage"]["0.80"]) for r in rand_rows]
        rand_rhos = [
            (100.0 * (row_1p["acc"] - r["acc"])) / ((row_1p["avg_tok"] - r["avg_tok"]) / 10000.0)
            if (row_1p["avg_tok"] - r["avg_tok"]) > 1.0
            else float("nan")
            for r in rand_rows
        ]
        finite_rhos = [x for x in rand_rhos if math.isfinite(x)]

        paired_sl_vs_rand = paired_cluster_bootstrap_selective(
            items_by_cfg["Random_StopLoss_s0"],
            items_by_cfg["PACT_StopLoss_T2_lo0.50"],
            n_problems=len(pids),
            n_draws=n_perms,
            coverages=(0.80,),
            n_boot=n_boot,
            seed=seed,
        )
        paired_rand_vs_1p = paired_cluster_bootstrap_selective(
            items_by_cfg["PACT_1Pass_t0.5"],
            items_by_cfg["Random_StopLoss_s0"],
            n_problems=len(pids),
            n_draws=n_perms,
            coverages=(0.80,),
            n_boot=n_boot,
            seed=seed,
        )

        out[ds_name] = {
            "n_problems": len(pids),
            "q_cond_given_t2_escalated": round(q_cond, 4),
            "pact_1pass": row_1p,
            "pact_stoploss": row_sl,
            "random_stoploss_5seed": {
                "acc": _agg_rand("acc"),
                "avg_tok": _agg_rand("avg_tok"),
                "aurc": _agg_rand("aurc"),
                "eaurc": _agg_rand("eaurc"),
                "risk_at_80": {
                    "mean": round(float(np.mean(rand_r80)), 5),
                    "min": round(float(np.min(rand_r80)), 5),
                    "max": round(float(np.max(rand_r80)), 5),
                },
                "stoploss_rate": _agg_rand("stoploss_rate"),
                "accept_fc_esr": _agg_rand("accept_fc_esr"),
                "rho_pp_per_10k_tok_mean": round(float(np.mean(finite_rhos)), 4) if finite_rhos else None,
            },
            "paired_bootstrap_stoploss_minus_random_s0": paired_sl_vs_rand,
            "paired_bootstrap_random_s0_minus_1pass": paired_rand_vs_1p,
        }
    return out


def _mark_pareto(rows: list[dict[str, Any]], *, x_key: str, y_key: str, maximize_y: bool) -> dict[str, bool]:
    """Return {config: is_pareto_non_dominated} minimizing x_key and either maximizing or minimizing y_key."""
    res: dict[str, bool] = {}
    for r in rows:
        xi = float(r[x_key])
        yi = float(r["risk_at_coverage"]["0.80"]) if y_key == "risk_at_80" else float(r[y_key])
        dom = False
        for o in rows:
            if o["config"] == r["config"]:
                continue
            xo = float(o[x_key])
            yo = float(o["risk_at_coverage"]["0.80"]) if y_key == "risk_at_80" else float(o[y_key])
            if maximize_y:
                better_or_eq = (xo <= xi + 1e-9) and (yo >= yi - 1e-9)
                strict = (xo < xi - 1e-9) or (yo > yi + 1e-9)
            else:
                better_or_eq = (xo <= xi + 1e-9) and (yo <= yi + 1e-9)
                strict = (xo < xi - 1e-9) or (yo < yi - 1e-9)
            if better_or_eq and strict:
                dom = True
                break
        res[r["config"]] = not dom
    return res


def _module_a4_threshold_sweep_pareto(
    datasets: dict[str, dict[str, Any]],
    a3_results: dict[str, Any],
    ver_ms_map: dict[str, float],
    ms_w: tuple[float, float],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """A4: Same-protocol one-sided PACT_1Pass threshold sweep + consensus/random/fixed/dynamic baselines."""
    out: dict[str, Any] = {}
    for ds_name in CORE_5_DATASETS:
        ds = datasets[ds_name]
        q_cond = float(a3_results[ds_name]["q_cond_given_t2_escalated"])
        specs: list[dict[str, Any]] = []
        for tau in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
            specs.append(
                {
                    "kind": "pact",
                    "family": "PACT_1Pass_Sweep",
                    "config": f"PACT_1Pass_t{tau:.2f}",
                    "cfg": PactRoutingConfig(tier1_tau=tau, tier2_tau=tau),
                    "passes": 1,
                }
            )
        for lo in (0.30, 0.40, 0.50, 0.60):
            tag = "PACT_StopLoss_T2_lo0.50_Locked" if abs(lo - 0.50) < 1e-9 else f"PACT_StopLoss_T2_lo{lo:.2f}"
            specs.append(
                {
                    "kind": "pact",
                    "family": "PACT_StopLoss_Sweep",
                    "config": tag,
                    "cfg": PactRoutingConfig(tier2_abort_tau=lo),
                    "passes": 1,
                }
            )
        specs.extend(
            [
                {"kind": "fixed_k", "family": "Fixed_K_p_adapt", "config": "Fixed_Hetero_K2_p_adapt", "k_per_fam": 1, "passes": 1},
                {"kind": "fixed_k", "family": "Fixed_K_p_adapt", "config": "Fixed_Hetero_K4_p_adapt", "k_per_fam": 2, "passes": 1},
                {"kind": "fixed_k", "family": "Fixed_K_p_adapt", "config": "Fixed_Hetero_K8_p_adapt", "k_per_fam": 4, "passes": 1},
                {"kind": "consensus_k2_k4", "family": "Consensus_StopLoss", "config": "Consensus_K2Accept_K4Stop_p_adapt", "passes": 1},
                {"kind": "random_stoploss", "family": "Random_StopLoss_Matched", "config": "Random_StopLoss_Matched_s0", "passes": 1, "sl_seed": seed + 101, "q_key": "default"},
                {"kind": "ablate_b", "family": "B_NoGate_VerVote", "config": "B_NoGate_VerVote_p_adapt", "passes": 1},
                {"kind": "esc", "family": "ESC", "config": "ESC_W2_Hetero", "passes": 0},
                {"kind": "ms_weighted", "family": "ModelSwitch_Weighted", "config": "MS_Weighted_k2+4", "passes": 0},
            ]
        )

        rows, _, _ = _eval_specs_on_dataset(
            ds, specs, ver_ms_per_trace=ver_ms_map[ds_name], ms_w=ms_w, n_perms=n_perms, seed=seed, q_cond_map={"default": q_cond}
        )
        p_tok_acc = _mark_pareto(rows, x_key="avg_tok", y_key="acc", maximize_y=True)
        p_tok_aurc = _mark_pareto(rows, x_key="avg_tok", y_key="aurc", maximize_y=False)
        p_tok_r80 = _mark_pareto(rows, x_key="avg_tok", y_key="risk_at_80", maximize_y=False)
        for r in rows:
            r["pareto_tok_acc"] = p_tok_acc[r["config"]]
            r["pareto_tok_aurc"] = p_tok_aurc[r["config"]]
            r["pareto_tok_risk80"] = p_tok_r80[r["config"]]

        # Compare PACT_StopLoss_T2_lo0.50_Locked vs Fixed_K4 and vs PACT_1Pass sweep
        by_cfg = {r["config"]: r for r in rows}
        sl_row = by_cfg["PACT_StopLoss_T2_lo0.50_Locked"]
        sweep_1p = [r for r in rows if r["family"] == "PACT_1Pass_Sweep"]
        dominates_any_1p_tok_acc = any(
            (sl_row["avg_tok"] <= r["avg_tok"] and sl_row["acc"] >= r["acc"] and (sl_row["avg_tok"] < r["avg_tok"] or sl_row["acc"] > r["acc"]))
            for r in sweep_1p
        )
        dominated_by_1p_tok_acc = any(
            (r["avg_tok"] <= sl_row["avg_tok"] and r["acc"] >= sl_row["acc"] and (r["avg_tok"] < sl_row["avg_tok"] or r["acc"] > sl_row["acc"]))
            for r in sweep_1p
        )

        out[ds_name] = {
            "n_problems": len(ds["pids"]),
            "strategies": rows,
            "stoploss_locked_summary": {
                "pareto_tok_acc": sl_row["pareto_tok_acc"],
                "pareto_tok_aurc": sl_row["pareto_tok_aurc"],
                "pareto_tok_risk80": sl_row["pareto_tok_risk80"],
                "dominates_at_least_one_1pass_tau_tok_acc": dominates_any_1p_tok_acc,
                "strictly_dominated_by_some_1pass_tau_tok_acc": dominated_by_1p_tok_acc,
            },
        }
    return out


def _module_a5_causal_streaming_logitz(
    datasets: dict[str, dict[str, Any]],
    ver_ms_map: dict[str, float],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """A5: Strictly causal StreamLogitZ observing ONLY actually generated traces + downward_only guard."""
    src_logits = np.asarray([_logit(sc) for sc in _valid_trace_scores(datasets["Hard-201"])], dtype=np.float64)
    mu_s, sd_s = float(np.mean(src_logits)), float(np.std(src_logits))

    eval_targets = ("GPQA-Diamond", "frozen200", "BlindDeepMath-100")
    policies = {
        "PACT_1Pass_t0.5": PactRoutingConfig(),
        "PACT_StopLoss_T2_lo0.50": PactRoutingConfig(tier2_abort_tau=0.50),
    }
    variants = (
        ("Raw", None),
        ("StreamLogitZ_Causal", False),
        ("StreamLogitZ_Causal_DownGuard", True),
    )

    out: dict[str, Any] = {
        "source_dataset": "Hard-201",
        "source_logit_mean": round(mu_s, 4),
        "source_logit_std": round(sd_s, 4),
        "datasets": {},
    }

    for ds_name in eval_targets:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        has_gen_lat = all("latency_s" in t for p in pids for t in (fam_a[p][:4] + fam_b[p][:4]))
        ver_ms = ver_ms_map[ds_name]

        ds_rows: list[dict[str, Any]] = []
        mece_out: dict[str, Any] = {}

        for pname, pcfg in policies.items():
            for vname, down_guard in variants:
                cfg_label = f"{pname}__{vname}"
                items: list[TrustworthyItem] = []
                ks: list[int] = []
                es_flags: list[bool] = []
                states: list[str] = []
                ptoks: list[int] = []
                otoks: list[int] = []
                gser: list[float] = []
                gpar: list[float] = []
                vsc: list[int] = []
                vms: list[float] = []
                buf_end_counts: list[int] = []
                mece_recs: list[dict[str, Any]] = []

                rng = random.Random(seed)
                for _ in range(n_perms):
                    aligner = (
                        None
                        if down_guard is None
                        else StreamingLogitZAligner(mu_s, sd_s, warmup_traces=40, downward_only=bool(down_guard))
                    )
                    for pid in pids:
                        a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                        rng.shuffle(a_tr)
                        rng.shuffle(b_tr)
                        a_k4, b_k4 = a_tr[:4], b_tr[:4]
                        gid = str(a_k4[0]["question_group_id"])

                        if aligner is None:
                            pr = route_prefix_causal(a_k4, b_k4, sfn, pcfg)
                            used = _prefix_traces_for_pact_tier(a_k4, b_k4, pr.exit_tier)
                        else:
                            pr, _, used = aligner.route_problem(a_k4, b_k4, sfn, pcfg)

                        items.append(TrustworthyItem(pid, gid, cfg_label, pr.has_answer, pr.correct, pr.confidence, pr.total_tokens))
                        ks.append(pr.k_used)
                        es_flags.append(pr.exit_tier < 3)
                        states.append(pr.exit_state)
                        if has_gen_lat:
                            ptoks.append(sum(int(t.get("prompt_tokens", 0)) for t in used))
                            otoks.append(sum(int(t.get("output_tokens", 0)) for t in used))
                            gser.append(sum(float(t["latency_s"]) for t in used))
                            gpar.append(_gen_par_pact(used, a_k4, b_k4))
                        sc_cnt = sum(1 for t in used if not t.get("skip_prm") and not t.get("is_length_truncated"))
                        vsc.append(sc_cnt)
                        vms.append(sc_cnt * ver_ms)

                        # Strictly causal MECE vs A_Ungated_SC on identical draw
                        ra = route_2x2_ablation(a_k4, b_k4, sfn, use_verifier_gate=False, use_verifier_vote=False, support_variant="full_tpcs")
                        pa = _prefix_traces_for_pact_tier(a_k4, b_k4, ra.exit_tier)
                        mece_recs.append(
                            {
                                "ungated_early_stopped": ra.exit_tier < 3,
                                "ungated_correct": ra.has_answer and ra.correct,
                                "ungated_exit_tier": ra.exit_tier,
                                "ungated_k_used": ra.k_used,
                                "ungated_tokens": ra.total_tokens,
                                "gated_early_stopped": pr.exit_tier < 3,
                                "gated_correct": pr.has_answer and pr.correct,
                                "gated_exit_tier": pr.exit_tier,
                                "gated_k_used": pr.k_used,
                                "gated_tokens": pr.total_tokens,
                                "prefix_has_valid_correct": _has_valid_correct(pa),
                                "full_has_valid_correct": _has_valid_correct(a_k4 + b_k4),
                            }
                        )
                    if aligner is not None:
                        buf_end_counts.append(aligner.n_observed_traces)

                row = _summarize_selective_draws(items, ks, len(pids), n_perms)
                row.update(compute_false_consensus_early_stop_metrics(items, es_flags))
                row.update(_split_accept_stoploss_metrics(items, states))
                row.update(
                    _compute_e2e_fields(
                        avg_tok=row["avg_tok"],
                        prompt_toks=ptoks,
                        output_toks=otoks,
                        gen_serial_list=gser,
                        gen_parallel_list=gpar,
                        ver_scored_counts=vsc,
                        ver_gpu_ms_list=vms,
                        ver_passes_per_trace=1,
                        has_gen_latency=has_gen_lat,
                    )
                )
                avg_buf_per_prob = (float(np.mean(buf_end_counts)) / len(pids)) if buf_end_counts else 0.0
                if aligner is not None:
                    assert avg_buf_per_prob <= row["avg_k"] + 1e-6, (
                        f"Causal leak check failed on {ds_name} {cfg_label}: avg_buf={avg_buf_per_prob} > avg_k={row['avg_k']}"
                    )
                st_cnt = collections.Counter(states)
                tot_n = max(1, len(states))
                row["exit_state_rates"] = {
                    k: round(st_cnt.get(k, 0) / tot_n, 4) for k in ("accept_t1", "stoploss_t1", "accept_t2", "stoploss_t2", "full_t3")
                }
                row["avg_buf_traces_per_problem"] = round(avg_buf_per_prob, 3)
                row["config"] = cfg_label
                ds_rows.append(row)
                mece_out[cfg_label] = analyze_early_stop_mechanism(mece_recs)

        out["datasets"][ds_name] = {
            "n_problems": len(pids),
            "strategies": ds_rows,
            "mece_over_A_Ungated_SC": mece_out,
        }
    return out


def _render_md(rep: dict[str, Any]) -> str:
    a12 = rep["module_a1_a2"]
    a3 = rep["module_a3_random_stoploss"]
    a4 = rep["module_a4_pareto"]
    a5 = rep["module_a5_causal_streaming"]
    lines = [
        "# PACT WP-15 Phase A Offline P0 Audit Report",
        "",
        f"- **Setup**: `n_perms={rep['n_perms']}`, `n_boot={rep['n_boot']}`, `seed={rep['seed']}`, `elapsed={rep['elapsed_s']}s`, `0` API calls, `0` GPU hours.",
        "- **Audits covered**: A1 (`Stop-Loss` renaming & split `accept_fc_esr`), A2 (Prop 1 VoI `P(W->R)` vs `P(R->W)` + `n_unique_problems` + cluster 95% CIs & Prop 2 `rho`), A3 (5-seed matched-budget random Stop-Loss), A4 (same-protocol `PACT_1Pass` sweep & Pareto frontier), A5 (strictly causal `StreamingLogitZAligner` + downward-shift guard).",
        "",
        "## A2 Part 1 · Proposition 1 VoI Bidirectional Decomposition (`P(W->R)` vs `P(R->W)`)",
        "",
    ]
    for ds_name, obj in a12["voi_curve"].items():
        lines.extend(
            [
                f"### {ds_name} (`n_problems={obj['n_problems']}`, `n_groups={obj['n_groups']}`, `n_escalated_draws={obj['n_escalated_draws']}`)",
                "",
                "| max_v4 Bin | UniqProb (UniqGrp) | Share | Irrec Rate (95% CI) | P(W→R) | P(R→W) | Net Gain G (95% CI) | ExtraTok/Draw |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for b in obj["bins"]:
            if b["n_draws"] == 0:
                lines.append(f"| `{b['bin']}` | 0 (0) | 0.0% | — | — | — | — | — |")
            else:
                ici = b["irrecoverable_ci95"]
                nci = b["net_gain_ci95"]
                ici_s = f"[{ici[0]*100:.1f}%, {ici[1]*100:.1f}%]" if ici else "—"
                nci_s = f"[{nci[0]*100:+.1f}, {nci[1]*100:+.1f}]pp" if nci else "—"
                lines.append(
                    f"| `{b['bin']}` | {b['n_unique_problems']} ({b['n_unique_groups']}) | {b['share_of_escalated']*100:.1f}% | {b['irrecoverable_rate']*100:.1f}% {ici_s} | {b['p_w_to_r']*100:.2f}% | {b['p_r_to_w']*100:.2f}% | **{b['net_gain']*100:+.2f}pp** {nci_s} | {b['extra_tok_per_draw']:,.0f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## A1 + A2 Part 2 · Proposition 2 Stop-Loss Trade-Off (`rho`) & Split Accept/Stop-Loss Rates",
            "",
            "| Dataset | SL Rate (95% CI) | ΔC_save Tok (95% CI) | ΔA_loss pp (95% CI) | ρ (pp / 10k tok, 95% CI) | P(W→R\\|B) / P(R→W\\|B) | 1Pass Acc-FC / SL-FC (StopLoss) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ds_name, r in a12["stoploss_rho"].items():
        slci = r["stoploss_rate_ci95"]
        dcci = r["delta_c_save_tok_ci95"]
        daci = r["delta_a_loss_pp_ci95"]
        rhoci = r["rho_pp_per_10k_tok_ci95"]
        rho_s = f"{r['rho_pp_per_10k_tok']:.3f}" if r["rho_pp_per_10k_tok"] is not None else "—"
        rhoci_s = f"[{rhoci[0]:.3f}, {rhoci[1]:.3f}]" if rhoci else "—"
        sl_s = f"{r['stoploss_rate']*100:.1f}% [{slci[0]*100:.1f}, {slci[1]*100:.1f}]" if slci else f"{r['stoploss_rate']*100:.1f}%"
        dc_s = f"{r['delta_c_save_tok']:,.0f} [{dcci[0]:,.0f}, {dcci[1]:,.0f}]" if dcci else f"{r['delta_c_save_tok']:,.0f}"
        da_s = f"{r['delta_a_loss_pp']:+.2f} [{daci[0]:+.2f}, {daci[1]:+.2f}]" if daci else f"{r['delta_a_loss_pp']:+.2f}"
        lines.append(
            f"| {ds_name} | {sl_s} | {dc_s} | {da_s} | {rho_s} {rhoci_s} | {r['p_w_to_r_given_B']*100:.1f}% / {r['p_r_to_w_given_B']*100:.1f}% | 1P `{r['pact_1pass_split']['accept_fc_esr']*100:.2f}%` / SL `{r['pact_stoploss_split']['accept_fc_esr']*100:.2f}%` (`{r['pact_stoploss_split']['stoploss_rate']*100:.1f}%`) |"
        )

    lines.extend(
        [
            "",
            "## A3 · Matched-Budget Random Stop-Loss Control (`5` seeds + Cluster Bootstrap)",
            "",
            "| Dataset | q_cond | PACT_1Pass (Acc / Tok / R@80) | PACT_StopLoss (Acc / Tok / R@80 / ρ) | Random_SL 5-Seed Mean (Acc / Tok / R@80 / ρ) | Δ(SL − Rand_s0): ΔAcc (p), ΔRisk@80 (p) |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for ds_name, obj in a3.items():
        p1 = obj["pact_1pass"]
        ps = obj["pact_stoploss"]
        rs = obj["random_stoploss_5seed"]
        pb = obj["paired_bootstrap_stoploss_minus_random_s0"]
        sl_dc = p1["avg_tok"] - ps["avg_tok"]
        sl_rho = (100.0 * (p1["acc"] - ps["acc"])) / (sl_dc / 10000.0) if sl_dc > 1.0 else None
        sl_rho_s = f"{sl_rho:.3f}" if sl_rho is not None else "—"
        rs_rho_s = f"{rs['rho_pp_per_10k_tok_mean']:.3f}" if rs["rho_pp_per_10k_tok_mean"] is not None else "—"
        lines.append(
            f"| {ds_name} | {obj['q_cond_given_t2_escalated']*100:.1f}% | {p1['acc']*100:.2f}% / {p1['avg_tok']:,.0f} / {p1['risk_at_coverage']['0.80']*100:.2f}% | {ps['acc']*100:.2f}% / {ps['avg_tok']:,.0f} / {ps['risk_at_coverage']['0.80']*100:.2f}% / {sl_rho_s} | {rs['acc']['mean']*100:.2f}% / {rs['avg_tok']['mean']:,.0f} / {rs['risk_at_80']['mean']*100:.2f}% / {rs_rho_s} | `{pb['acc']['diff_B_minus_A']*100:+.2f}pp` ({pb['acc']['p_value_display']}), `{pb['risk_at_80']['diff_B_minus_A']*100:+.2f}pp` ({pb['risk_at_80']['p_value_display']}) |"
        )

    lines.extend(["", "## A4 · Same-Protocol One-Sided Sweep & Pareto Frontier", ""])
    for ds_name, obj in a4.items():
        s = obj["stoploss_locked_summary"]
        lines.extend(
            [
                f"### {ds_name} (Locked StopLoss Pareto: Tok-Acc=`{s['pareto_tok_acc']}`, Tok-AURC=`{s['pareto_tok_aurc']}`, Tok-Risk80=`{s['pareto_tok_risk80']}`, DominatedBy1PassTau=`{s['strictly_dominated_by_some_1pass_tau_tok_acc']}`)",
                "",
                "| Strategy | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | Acc-FC-ESR | StopLoss | Pareto (T-Acc / T-AURC / T-R80) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in obj["strategies"]:
            lines.append(
                f"| `{r['config']}` | {r['avg_tok']:,.0f} | {r['acc']*100:.2f}% | {r['aurc']:.5f} | {r['risk_at_coverage']['0.80']*100:.2f}% | {r['accept_fc_esr']*100:.2f}% | {r['stoploss_rate']*100:.1f}% | {r['pareto_tok_acc']} / {r['pareto_tok_aurc']} / {r['pareto_tok_risk80']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## A5 · Strictly Causal `StreamingLogitZAligner` (Zero Unobserved-Trace Leak + DownGuard)",
            "",
            f"- Source (`{a5['source_dataset']}`): `logit_mean={a5['source_logit_mean']:+.4f}`, `logit_std={a5['source_logit_std']:.4f}`.",
            "",
        ]
    )
    for ds_name, obj in a5["datasets"].items():
        lines.extend(
            [
                f"### {ds_name} (`n={obj['n_problems']}`)",
                "",
                "| Strategy | AvgK (Buf/Prob) | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | StopLoss | RecInt / RecFlip / TC_FalseInt / TC_Harm |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for r in obj["strategies"]:
            ov = obj["mece_over_A_Ungated_SC"][r["config"]]
            rec_i = ov["interception_and_recovery"]["recoverable_interception_rate"] * 100
            rec_f = ov["interception_and_recovery"]["recoverable_true_flip_rate"] * 100
            tc_fi = ov["true_consensus_cost"]["false_interception_rate"] * 100
            tc_h = ov["true_consensus_cost"]["harm_rate_over_tc"] * 100
            lines.append(
                f"| `{r['config']}` | {r['avg_k']:.2f} ({r['avg_buf_traces_per_problem']:.2f}) | {r['avg_tok']:,.0f} | {r['acc']*100:.2f}% | {r['aurc']:.5f} | {r['risk_at_coverage']['0.80']*100:.2f}% | {r['stoploss_rate']*100:.1f}% | {rec_i:.1f}% / {rec_f:.1f}% / **{tc_fi:.1f}%** / {tc_h:.3f}% |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WP-15 Phase A P0 offline audit suite.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    ms_w = (float(lock["modelswitch_external_weights_hard201"]["DS"]), float(lock["modelswitch_external_weights_hard201"]["Q38"]))

    datasets = _load_all_datasets()
    datasets["BlindDeepMath-100"] = _load_bundle_dataset(DM100_DIR / "blind_dm100_meta.jsonl", DM100_DIR / "scores", "dm100")
    datasets["Blind2026-90"] = _load_bundle_dataset(BLIND90_DIR / "blind2026_90_meta.jsonl", BLIND90_DIR / "scores", "blind2026_90")

    rf_art = _load_rf_artifacts()
    tc = _timing_constants(rf_art["bench"])
    dm_timing = json.loads((DM100_DIR / "scores" / "wp14_gpu_timing.json").read_text(encoding="utf-8"))["bundles"]
    ver_ms_map = {
        "Hard-201": float(tc["qwen_adapt_unmerged_hard201_ms"]),
        "BeyondAIME-100": float(tc["qwen_adapt_unmerged_hard201_ms"]),
        "frozen200": float(tc["qwen_adapt_unmerged_frozen200_ms"]),
        "DS_GLM_frozen200": float(tc["qwen_adapt_unmerged_frozen200_ms"]),
        "GPQA-Diamond": float(tc["qwen_adapt_unmerged_frozen200_ms"]),
        "BlindDeepMath-100": float(dm_timing["dm100"]["stage2b_p_adapt"]["mean_ms"]),
        "Blind2026-90": float(dm_timing["blind2026_90"]["stage2b_p_adapt"]["mean_ms"]),
    }

    print("[wp15-audit] Running Module A1+A2 (VoI + StopLoss rho)...", flush=True)
    a12 = _module_a1_a2_voi_and_rho(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print("[wp15-audit] Running Module A3 (Matched Random StopLoss)...", flush=True)
    a3 = _module_a3_matched_random_stoploss(datasets, ver_ms_map, ms_w, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print("[wp15-audit] Running Module A4 (1Pass Threshold Sweep + Pareto)...", flush=True)
    a4 = _module_a4_threshold_sweep_pareto(datasets, a3, ver_ms_map, ms_w, n_perms=args.n_perms, seed=args.seed)
    print("[wp15-audit] Running Module A5 (Causal Streaming LogitZ)...", flush=True)
    a5 = _module_a5_causal_streaming_logitz(datasets, ver_ms_map, n_perms=args.n_perms, seed=args.seed)

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "module_a1_a2": a12,
        "module_a3_random_stoploss": a3,
        "module_a4_pareto": a4,
        "module_a5_causal_streaming": a5,
    }
    (OUT_DIR / "pact_wp15_audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "PACT_WP15_AUDIT_REPORT.md").write_text(_render_md(report), encoding="utf-8")
    print(f"[wp15-audit] COMPLETE in {report['elapsed_s']}s -> {OUT_DIR / 'PACT_WP15_AUDIT_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
