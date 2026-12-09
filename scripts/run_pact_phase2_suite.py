"""PACT Phase 2 comprehensive evaluation suite (WP-6 through WP-9).

Modules:
  - Module 1 (WP-6): Per-draw independent question-group LTT risk control (fixes pseudoreplication)
                     + per-draw exploratory cross-distribution transfer.
  - Module 2 (WP-7): Faithful ModelSwitch (AAAI 2026) baseline, False-Consensus Early-Stop Rate (FC-ESR),
                     and Cost-at-Matched-Risk frontier across ESC / ASC / ModelSwitch / Jury / Fixed / PACT.
  - Module 3 (WP-8): Controlled 2x2 factorial ablation (verifier gating x verifier vote),
                     Track 1 dev-set PACT-Lite lock-in across 7 configs,
                     and Tier-Conditioned post-hoc Platt calibration (Hard-201 -> frozen200).
  - Module 4 (WP-9): Direct same-trace & same-hardware ReasonFlux-PRM-1.5B / 7B comparison (if scored files exist).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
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
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.pact import (
    PactRoutingConfig,
    apply_platt_calibrator,
    apply_tier_conditioned_platt,
    compute_cost_at_matched_risk,
    compute_eaurc,
    compute_ece_and_brier,
    compute_false_consensus_early_stop_metrics,
    compute_risk_at_coverage,
    compute_tie_averaged_aurc,
    compute_tpcs_support,
    evaluate_exploratory_cross_dist_transfer,
    evaluate_llm_jury,
    evaluate_modelswitch,
    evaluate_per_draw_split_conformal_risk_control,
    fit_platt_calibrator,
    fit_tier_conditioned_platt,
    paired_cluster_bootstrap_selective,
    route_2x2_ablation,
    route_prefix_causal,
)
from scripts.run_pact_upgrade_suite import (
    COVERAGES_FULL,
    _load_all_datasets,
    _load_jsonl,
    _run_asc_causal,
    _run_esc_causal,
    _score_fn_from_map,
    _summarize_selective_draws,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "pact_phase2"
RF_DIR = OUT_DIR / "reasonflux_prm"


def _eval_pact_sweep_row(
    family_name: str,
    cfg_label: str,
    pids: list[str],
    fam_a: dict[str, list[dict[str, Any]]],
    fam_b: dict[str, list[dict[str, Any]]],
    score_fn: Callable[[dict[str, Any]], float],
    cfg: PactRoutingConfig,
    *,
    n_perms: int,
    seed: int,
) -> tuple[dict[str, Any], list[TrustworthyItem], list[bool], list[int]]:
    items: list[TrustworthyItem] = []
    es_flags: list[bool] = []
    tiers: list[int] = []
    ks: list[int] = []
    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            res = route_prefix_causal(a_tr[:4], b_tr[:4], score_fn, cfg)
            items.append(TrustworthyItem(pid, res.question_group_id, cfg_label, res.has_answer, res.correct, res.confidence, res.total_tokens))
            es_flags.append(res.exit_tier < 3)
            tiers.append(res.exit_tier)
            ks.append(res.k_used)
    summ = _summarize_selective_draws(items, ks, len(pids), n_perms)
    summ["family"] = family_name
    summ["config"] = cfg_label
    summ.update(compute_false_consensus_early_stop_metrics(items, es_flags))
    return summ, items, es_flags, tiers


def _run_module1_fixed_ltt(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    seed: int,
) -> dict[str, Any]:
    """WP-6: Per-draw independent question-group LTT risk control + exploratory transfer."""
    out: dict[str, Any] = {}
    for ds_name, targets in (("frozen200", (0.05, 0.08, 0.10, 0.15)), ("Hard-201", (0.08, 0.10, 0.15, 0.20))):
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn_tri = _score_fn_from_map(ds["wmaps"]["Tri_View"])
        sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])

        # Collect paired items across n_perms
        by_m: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
        rng = random.Random(seed)
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])

                rq, cq = compute_tpcs_support(b_k4, None, variant="filter_unweighted_k")
                by_m["Homo_Q38_K4_SC"].append(TrustworthyItem(pid, gid, "Q38", rq["majority_answer"] is not None, bool(rq["majority_correct"]), cq, 0))

                rh8, ch8 = compute_tpcs_support(a_k4 + b_k4, None, variant="filter_unweighted_k")
                by_m["Hetero_K8_SC"].append(TrustworthyItem(pid, gid, "H8", rh8["majority_answer"] is not None, bool(rh8["majority_correct"]), ch8, 0))

                ru = route_prefix_causal(
                    a_k4, b_k4, lambda t: 1.0, PactRoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, support_variant="filter_unweighted_k")
                )
                by_m["Adap_Ungated_SC"].append(TrustworthyItem(pid, gid, "Ungated", ru.has_answer, ru.correct, ru.confidence, ru.total_tokens))

                for mname, sfn, var in (
                    ("PACT_p_adapt_TPCS", sfn_adapt, "full_tpcs"),
                    ("PACT_p_adapt_Kvalid", sfn_adapt, "filter_only_kvalid"),
                    ("PACT_TriView_TPCS", sfn_tri, "full_tpcs"),
                ):
                    rp = route_prefix_causal(a_k4, b_k4, sfn, PactRoutingConfig(support_variant=var))
                    by_m[mname].append(TrustworthyItem(pid, gid, mname, rp.has_answer, rp.correct, rp.confidence, rp.total_tokens))

        out[f"{ds_name}_per_draw_in_domain_LTT"] = {
            mname: evaluate_per_draw_split_conformal_risk_control(
                its, n_problems=len(pids), n_draws=n_perms, target_risks=targets, delta=0.10, cal_frac=0.5
            )
            for mname, its in by_m.items()
        }
        out[f"_{ds_name}_items"] = by_m

    # Exploratory per-draw transfer: Hard-201 -> frozen200
    h201_its = out.pop("_Hard-201_items")
    f200_its = out.pop("_frozen200_items")
    out["exploratory_Hard201_to_frozen200_transfer"] = {
        mname: evaluate_exploratory_cross_dist_transfer(
            h201_its[mname],
            f200_its[mname],
            n_dev=len(datasets["Hard-201"]["pids"]),
            n_test=len(datasets["frozen200"]["pids"]),
            n_draws=n_perms,
            target_risks=(0.05, 0.08, 0.10),
            delta=0.10,
        )
        for mname in ("Homo_Q38_K4_SC", "Hetero_K8_SC", "Adap_Ungated_SC", "PACT_p_adapt_TPCS", "PACT_TriView_TPCS")
    }
    return out


def _run_module2_modelswitch_and_matched_risk_cost(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-7: Faithful ModelSwitch (AAAI 2026) + FC-ESR + Cost-at-Matched-Risk frontier."""
    ms_out: dict[str, Any] = {}
    frontier_out: dict[str, Any] = {}

    for ds_name in ("Hard-201", "frozen200"):
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn_tri = _score_fn_from_map(ds["wmaps"]["Tri_View"])
        sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])
        sfn_dual = _score_fn_from_map(ds["wmaps"]["Dual_zs_adapt"])

        # 1. ModelSwitch sweeps (DS->Q38, Q38->DS, k_first in {2,4}, gamma in {0.50, 0.75, 1.00}, + verifier)
        ms_specs = [
            ("ModelSwitch_DS2Q38_k2_g1.0", "a_then_b", 2, 4, 1.00, None),
            ("ModelSwitch_DS2Q38_k4_g0.75", "a_then_b", 4, 4, 0.75, None),
            ("ModelSwitch_DS2Q38_k4_g1.0", "a_then_b", 4, 4, 1.00, None),
            ("ModelSwitch_Q38toDS_k2_g1.0", "b_then_a", 2, 4, 1.00, None),
            ("ModelSwitch_Q38toDS_k4_g0.75", "b_then_a", 4, 4, 0.75, None),
            ("ModelSwitch_Q38toDS_k4_g1.0", "b_then_a", 4, 4, 1.00, None),
            ("ModelSwitch_DS2Q38_k2_g1.0+p_adapt", "a_then_b", 2, 4, 1.00, sfn_adapt),
            ("ModelSwitch_Q38toDS_k2_g1.0+p_adapt", "b_then_a", 2, 4, 1.00, sfn_adapt),
        ]

        ms_items: dict[str, list[TrustworthyItem]] = {k: [] for k, *_ in ms_specs}
        ms_es: dict[str, list[bool]] = {k: [] for k, *_ in ms_specs}
        ms_k: dict[str, list[int]] = {k: [] for k, *_ in ms_specs}

        # Also collect ESC, ASC, Ungated, Fixed K4/K8 for direct FC-ESR & matched-risk frontier
        other_names = ("ESC_W2_Hetero", "ESC_W4_Hetero", "ASC_p0.85_Hetero", "ASC_p0.90_Hetero", "ASC_p0.95_Hetero", "Adap_Ungated_SC", "Fixed_Hetero_K4_Tri", "Fixed_Hetero_K8_Tri")
        other_items: dict[str, list[TrustworthyItem]] = {k: [] for k in other_names}
        other_es: dict[str, list[bool]] = {k: [] for k in other_names}
        other_k: dict[str, list[int]] = {k: [] for k in other_names}

        rng = random.Random(seed)
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])

                for mname, order, kf, ks_2, gamma, sfn in ms_specs:
                    mr = evaluate_modelswitch(a_k4, b_k4, consistency_threshold=gamma, k_first=kf, k_second=ks_2, order=order, score_fn=sfn)
                    ms_items[mname].append(TrustworthyItem(pid, gid, mname, mr["has_answer"], mr["correct"], mr["confidence"], mr["total_tokens"]))
                    ms_es[mname].append(mr["early_stopped"])
                    ms_k[mname].append(mr["k_used"])

                interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
                for bname, seq_sel in (
                    ("ESC_W2_Hetero", _run_esc_causal(interleaved, window=2)),
                    ("ESC_W4_Hetero", _run_esc_causal(interleaved, window=4)),
                    ("ASC_p0.85_Hetero", _run_asc_causal(interleaved, p_stop=0.85, min_k=2)),
                    ("ASC_p0.90_Hetero", _run_asc_causal(interleaved, p_stop=0.90, min_k=2)),
                    ("ASC_p0.95_Hetero", _run_asc_causal(interleaved, p_stop=0.95, min_k=2)),
                ):
                    rb, cb = compute_tpcs_support(seq_sel, None, variant="filter_unweighted_k")
                    other_items[bname].append(TrustworthyItem(pid, gid, bname, rb["majority_answer"] is not None, bool(rb["majority_correct"]), cb, sum(int(t["total_tokens"]) for t in seq_sel)))
                    other_es[bname].append(len(seq_sel) < 8)
                    other_k[bname].append(len(seq_sel))

                ru = route_prefix_causal(a_k4, b_k4, lambda t: 1.0, PactRoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, support_variant="filter_unweighted_k"))
                other_items["Adap_Ungated_SC"].append(TrustworthyItem(pid, gid, "Ungated", ru.has_answer, ru.correct, ru.confidence, ru.total_tokens))
                other_es["Adap_Ungated_SC"].append(ru.exit_tier < 3)
                other_k["Adap_Ungated_SC"].append(ru.k_used)

                for fname, pool in (("Fixed_Hetero_K4_Tri", a_k4[:2] + b_k4[:2]), ("Fixed_Hetero_K8_Tri", a_k4 + b_k4)):
                    ws = [0.0 if t.get("skip_prm") else float(sfn_tri(t)) for t in pool]
                    rf, cf = compute_tpcs_support(pool, ws, variant="full_tpcs")
                    other_items[fname].append(TrustworthyItem(pid, gid, fname, rf["majority_answer"] is not None, bool(rf["majority_correct"]), cf, sum(int(t["total_tokens"]) for t in pool)))
                    other_es[fname].append(False)
                    other_k[fname].append(len(pool))

        strategy_rows: list[dict[str, Any]] = []
        ms_summary: dict[str, Any] = {}
        for mname, *_ in ms_specs:
            s = _summarize_selective_draws(ms_items[mname], ms_k[mname], len(pids), n_perms)
            s.update(compute_false_consensus_early_stop_metrics(ms_items[mname], ms_es[mname]))
            s["family"] = "ModelSwitch+Verifier" if "+p_adapt" in mname else "ModelSwitch"
            s["config"] = mname
            ms_summary[mname] = s
            strategy_rows.append(s)

        for oname in other_names:
            s = _summarize_selective_draws(other_items[oname], other_k[oname], len(pids), n_perms)
            s.update(compute_false_consensus_early_stop_metrics(other_items[oname], other_es[oname]))
            fam_lbl = "ESC" if oname.startswith("ESC") else ("ASC" if oname.startswith("ASC") else ("Fixed_Verifier" if oname.startswith("Fixed") else "Ungated_SC"))
            s["family"] = fam_lbl
            s["config"] = oname
            strategy_rows.append(s)

        # Sweep PACT thresholds tau in {0.30, 0.40, 0.50, 0.60, 0.70} for p_adapt, Dual, TriView
        pact_items_ref: dict[str, list[TrustworthyItem]] = {}
        for v_lbl, sfn in (("PACT_p_adapt", sfn_adapt), ("PACT_Dual", sfn_dual), ("PACT_TriView", sfn_tri)):
            for tau in (0.30, 0.40, 0.50, 0.60, 0.70):
                for var in ("full_tpcs", "filter_only_kvalid"):
                    if tau != 0.50 and var == "filter_only_kvalid":
                        continue
                    cfg_s = PactRoutingConfig(mode="2to4to8", tier1_tau=tau, tier2_tau=tau, tier2_min_votes=3, support_variant=var)
                    lbl = f"{v_lbl}_t{tau:.1f}_{'Kvalid' if var=='filter_only_kvalid' else 'TPCS'}"
                    s_row, its, _, _ = _eval_pact_sweep_row(v_lbl, lbl, pids, fam_a, fam_b, sfn, cfg_s, n_perms=n_perms, seed=seed)
                    strategy_rows.append(s_row)
                    if tau == 0.50 and var == "full_tpcs":
                        pact_items_ref[v_lbl] = its

        # Add Jury 2-fam and 3-fam on frozen200 to strategy_rows
        if ds_name == "frozen200":
            glm_by_pid = datasets["DS_GLM_frozen200"]["glm_only_by_pid"]
            for jlbl, k_each, n_fams in (("Jury_2Fam_K4", 2, 2), ("Jury_2Fam_K8", 4, 2), ("Jury_3Fam_K6", 2, 3), ("Jury_3Fam_K12", 4, 3)):
                j_its, j_ks = [], []
                rng_j = random.Random(seed)
                for _ in range(n_perms):
                    for pid in pids:
                        a_t, b_t, c_t = list(fam_a[pid]), list(fam_b[pid]), list(glm_by_pid[pid])
                        rng_j.shuffle(a_t)
                        rng_j.shuffle(b_t)
                        rng_j.shuffle(c_t)
                        fams = [a_t[:k_each], b_t[:k_each]] if n_fams == 2 else [a_t[:k_each], b_t[:k_each], c_t[:k_each]]
                        jr = evaluate_llm_jury(fams, mode="equal_family")
                        j_its.append(TrustworthyItem(pid, str(a_t[0]["question_group_id"]), jlbl, jr["has_answer"], jr["correct"], jr["confidence"], jr["total_tokens"]))
                        j_ks.append(jr["k_used"])
                sj = _summarize_selective_draws(j_its, j_ks, len(pids), n_perms)
                sj.update({"family": "LLM_Jury", "config": jlbl, "early_stop_rate": 0.0, "early_stop_error_rate": 0.0, "fc_esr": 0.0})
                strategy_rows.append(sj)

        paired_vs_ms = {
            f"PACT_Dual_vs_{ms_k}": paired_cluster_bootstrap_selective(
                ms_items[ms_k], pact_items_ref["PACT_Dual"], n_problems=len(pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
            )
            for ms_k in ("ModelSwitch_Q38toDS_k2_g1.0", "ModelSwitch_DS2Q38_k2_g1.0", "ModelSwitch_Q38toDS_k4_g0.75")
        }

        risk_targets = (0.06, 0.065, 0.075, 0.085) if ds_name == "Hard-201" else (0.005, 0.01, 0.015, 0.02)
        min_acc = 0.85 if ds_name == "Hard-201" else 0.94
        cost_at_risk = compute_cost_at_matched_risk(strategy_rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=min_acc)
        cost_at_risk_no_acc = compute_cost_at_matched_risk(strategy_rows, coverage_key="0.80", risk_targets=risk_targets, min_acc=None)

        ms_out[ds_name] = {"modelswitch_summary": ms_summary, "paired_vs_PACT_Dual": paired_vs_ms}
        frontier_out[ds_name] = {
            "all_points": strategy_rows,
            "cost_at_matched_risk80_with_acc_floor": cost_at_risk,
            "cost_at_matched_risk80_unconstrained": cost_at_risk_no_acc,
        }

    return {"modelswitch": ms_out, "cost_at_matched_risk_and_fcesr": frontier_out}


def _run_module3_2x2_pact_lite_and_tier_calib(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-8: 2x2 factorial ablation + dev-locked PACT-Lite selection + Tier-Conditioned Platt calibration."""
    # 1. Clean 2x2 factorial ablation on Hard-201 and frozen200 across p_adapt, Dual, Tri_View
    ablation_2x2: dict[str, Any] = {}
    for ds_name in ("Hard-201", "frozen200"):
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        ablation_2x2[ds_name] = {}

        for vname in ("p_adapt", "Dual_zs_adapt", "Tri_View"):
            sfn = _score_fn_from_map(ds["wmaps"][vname])
            cells = (
                ("A_NoGate_NoVote", False, False),
                ("B_NoGate_VerVote", False, True),
                ("C_VerGate_NoVote", True, False),
                ("D_VerGate_VerVote", True, True),
            )
            c_items: dict[str, list[TrustworthyItem]] = {c[0]: [] for c in cells}
            c_es: dict[str, list[bool]] = {c[0]: [] for c in cells}
            c_k: dict[str, list[int]] = {c[0]: [] for c in cells}

            rng = random.Random(seed)
            for _ in range(n_perms):
                for pid in pids:
                    a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                    rng.shuffle(a_tr)
                    rng.shuffle(b_tr)
                    a_k4, b_k4 = a_tr[:4], b_tr[:4]
                    for cname, ug, uv in cells:
                        res = route_2x2_ablation(a_k4, b_k4, sfn, use_verifier_gate=ug, use_verifier_vote=uv, support_variant="full_tpcs")
                        c_items[cname].append(TrustworthyItem(pid, res.question_group_id, cname, res.has_answer, res.correct, res.confidence, res.total_tokens))
                        c_es[cname].append(res.exit_tier < 3)
                        c_k[cname].append(res.k_used)

            c_summary = {}
            for cname, *_ in cells:
                s = _summarize_selective_draws(c_items[cname], c_k[cname], len(pids), n_perms)
                s.update(compute_false_consensus_early_stop_metrics(c_items[cname], c_es[cname]))
                c_summary[cname] = s

            paired = {
                f"D_minus_{ref}": paired_cluster_bootstrap_selective(
                    c_items[ref], c_items["D_VerGate_VerVote"], n_problems=len(pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
                )
                for ref in ("A_NoGate_NoVote", "B_NoGate_VerVote", "C_VerGate_NoVote")
            }
            ablation_2x2[ds_name][vname] = {"cells": c_summary, "paired": paired}

    # 2. PACT-Lite Dev-set lock-in (Hard-201) + 7-config transfer evaluation
    candidates = (
        ("PACT_1Pass_p_adapt_TPCS", "p_adapt", "full_tpcs"),
        ("PACT_1Pass_p_adapt_Kvalid", "p_adapt", "filter_only_kvalid"),
        ("PACT_Dual_TPCS", "Dual_zs_adapt", "full_tpcs"),
        ("PACT_Dual_Kvalid", "Dual_zs_adapt", "filter_only_kvalid"),
        ("PACT_TriView_TPCS", "Tri_View", "full_tpcs"),
    )
    pact_lite_table: dict[str, Any] = {}
    h201_cache: dict[str, tuple[list[TrustworthyItem], list[int]]] = {}
    f200_cache: dict[str, tuple[list[TrustworthyItem], list[int]]] = {}

    for ds_name, ds in datasets.items():
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        ds_res: dict[str, Any] = {"kind": ds["kind"], "n_problems": len(pids), "candidates": {}}
        for clbl, vkey, var in candidates:
            sfn = _score_fn_from_map(ds["wmaps"][vkey])
            s_row, its, _, tiers = _eval_pact_sweep_row(
                "PACT", clbl, pids, fam_a, fam_b, sfn, PactRoutingConfig(support_variant=var), n_perms=n_perms, seed=seed
            )
            ds_res["candidates"][clbl] = s_row
            if ds_name == "Hard-201":
                h201_cache[clbl] = (its, tiers)
            elif ds_name == "frozen200":
                f200_cache[clbl] = (its, tiers)
        pact_lite_table[ds_name] = ds_res

    # 3. Tier-Conditioned Post-Hoc Platt Calibration (Hard-201 -> frozen200)
    tier_calib_out: dict[str, Any] = {}
    for clbl in ("PACT_1Pass_p_adapt_TPCS", "PACT_Dual_TPCS", "PACT_TriView_TPCS"):
        h_its, h_tiers = h201_cache[clbl]
        f_its, f_tiers = f200_cache[clbl]
        n_f = len(datasets["frozen200"]["pids"])

        h_scores = [float(x.confidence) if x.has_answer else 0.0 for x in h_its]
        h_labels = [1 if (x.has_answer and x.correct) else 0 for x in h_its]
        f_scores = [float(x.confidence) if x.has_answer else 0.0 for x in f_its]

        pl_global = fit_platt_calibrator(h_scores, h_labels)
        pl_tier = fit_tier_conditioned_platt(h_scores, h_labels, h_tiers, min_samples_per_tier=20)

        f_global_p = apply_platt_calibrator(f_scores, pl_global)
        f_tier_p = apply_tier_conditioned_platt(f_scores, f_tiers, pl_tier)

        def _swap(its: list[TrustworthyItem], new_p: list[float], tag: str) -> list[TrustworthyItem]:
            return [
                TrustworthyItem(x.problem_id, x.question_group_id, tag, x.has_answer, x.correct, float(p) if x.has_answer else 0.0, x.total_tokens)
                for x, p in zip(its, new_p)
            ]

        tier_calib_out[clbl] = {
            "raw": _summarize_selective_draws(f_its, [1] * len(f_its), n_f, n_perms),
            "global_platt_transfer": _summarize_selective_draws(_swap(f_its, f_global_p, "g_platt"), [1] * len(f_its), n_f, n_perms),
            "tier_conditioned_platt_transfer": _summarize_selective_draws(_swap(f_its, f_tier_p, "t_platt"), [1] * len(f_its), n_f, n_perms),
            "per_tier_platt_params": {str(t): {"slope": c.slope, "intercept": c.intercept} for t, c in pl_tier.per_tier.items()},
        }

    return {
        "ablation_2x2": ablation_2x2,
        "pact_lite_7configs": pact_lite_table,
        "tier_conditioned_calibration_frozen200": tier_calib_out,
    }


def _run_module4_reasonflux_prm(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-9: Direct same-trace & same-hardware evaluation of Gen-Verse/ReasonFlux-PRM-1.5B & 7B."""
    bench_p = RF_DIR / "same_gpu_latency_benchmark.json"
    pairs = (
        ("frozen200", RF_DIR / "rf15b_frozen200.jsonl", RF_DIR / "rf7b_frozen200.jsonl"),
        ("Hard-201", RF_DIR / "rf15b_hard201.jsonl", RF_DIR / "rf7b_hard201.jsonl"),
    )
    if not any(p15.exists() or p7.exists() for _, p15, p7 in pairs):
        return {"available": False, "reason": "No ReasonFlux-PRM scored files found yet."}

    out: dict[str, Any] = {
        "available": True,
        "same_gpu_latency_benchmark": json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.exists() else None,
        "datasets": {},
    }

    for ds_name, p15, p7 in pairs:
        if not (p15.exists() and p7.exists()):
            continue
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        meta_rows = ds["meta"]
        ds_set = set(pids)
        valid_rows = [r for r in meta_rows if (not r["skip_prm"]) and r["cohort"] in ("deepseek", "qwen3_8") and r["problem_id"] in ds_set]

        rf15_rows = {d["trace_key"]: d for d in _load_jsonl(p15)}
        rf7_rows = {d["trace_key"]: d for d in _load_jsonl(p7)}

        wmaps = {
            "RF_1.5B_last": {tk: float(d["prm_last"]) for tk, d in rf15_rows.items()},
            "RF_1.5B_mean": {tk: float(d["prm_mean"]) for tk, d in rf15_rows.items()},
            "RF_7B_last": {tk: float(d["prm_last"]) for tk, d in rf7_rows.items()},
            "RF_7B_mean": {tk: float(d["prm_mean"]) for tk, d in rf7_rows.items()},
            "Qwen7B_p_zs": ds["wmaps"]["p_zs"],
            "Qwen7B_p_adapt": ds["wmaps"]["p_adapt"],
            "PACT_Dual": ds["wmaps"]["Dual_zs_adapt"],
            "PACT_TriView": ds["wmaps"]["Tri_View"],
        }

        # Trace-level metrics & timing
        trace_cal: dict[str, Any] = {}
        for vname, vm in wmaps.items():
            sub_rows = [r for r in valid_rows if r["trace_key"] in vm]
            ps = [float(vm[r["trace_key"]]) for r in sub_rows]
            y_lbl = [1 if r["correct"] else 0 for r in sub_rows]
            y_err = [0 if r["correct"] else 1 for r in sub_rows]
            cb = compute_ece_and_brier(ps, y_lbl)
            au = compute_auroc(ps, y_err)
            lat = None
            if vname.startswith("RF_1.5B"):
                lat = round(float(np.mean([float(rf15_rows[r["trace_key"]]["latency_ms"]) for r in sub_rows])), 2)
            elif vname.startswith("RF_7B"):
                lat = round(float(np.mean([float(rf7_rows[r["trace_key"]]["latency_ms"]) for r in sub_rows])), 2)
            trace_cal[vname] = {"n": len(ps), "auroc": round(float(au), 4) if au is not None else None, **cb, "mean_latency_ms": lat}

        # Routing evaluation under identical Prefix-Causal Tiered Router
        route_items: dict[str, list[TrustworthyItem]] = {v: [] for v in wmaps}
        route_k: dict[str, list[int]] = {v: [] for v in wmaps}
        cfg_default = PactRoutingConfig()
        rng = random.Random(seed)
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                for vname, vm in wmaps.items():
                    res = route_prefix_causal(a_k4, b_k4, _score_fn_from_map(vm), cfg_default)
                    route_items[vname].append(TrustworthyItem(pid, res.question_group_id, vname, res.has_answer, res.correct, res.confidence, res.total_tokens))
                    route_k[vname].append(res.k_used)

        route_summary = {v: _summarize_selective_draws(route_items[v], route_k[v], len(pids), n_perms) for v in wmaps}
        paired = {
            f"{pact_v}_vs_{rf_v}": paired_cluster_bootstrap_selective(
                route_items[rf_v], route_items[pact_v], n_problems=len(pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
            )
            for pact_v in ("Qwen7B_p_adapt", "PACT_Dual")
            for rf_v in ("RF_1.5B_last", "RF_7B_last")
        }
        out["datasets"][ds_name] = {
            "trace_level": trace_cal,
            "routing_level": route_summary,
            "paired_comparisons": paired,
        }

    return out


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PACT Phase 2 审稿终极加固评测报告（WP-6 ~ WP-9）",
        "",
        f"- 排列：`{report['n_perms']}` × 簇 Bootstrap：`{report['n_boot']}`（按 `question_group_id` 聚簇）",
        f"- 耗时：`{report['elapsed_s']}s` · `results/track2-frozen200/` 只读未改",
        "",
        "---",
        "",
        "## Module 1 (WP-6)：修复伪重复后的逐排列独立题组 LTT 有限样本风险控制",
        "",
    ]
    m1 = report["module1_fixed_ltt"]
    for key in ("frozen200_per_draw_in_domain_LTT", "Hard-201_per_draw_in_domain_LTT"):
        lines.extend([f"### {key}", "", "| 方法 | Target α | N_cal_groups | Mean Thr | Mean Cov | Mean Risk | P90 Risk | Empirical Ctrl Rate |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for mn, rows in m1[key].items():
            for r in rows:
                lines.append(
                    f"| `{mn}` | {r['target_risk']:.2f} | {r['n_cal_groups']} | {r['mean_threshold']:.4f} | {r['mean_coverage']:.4f} | {r['mean_test_risk']:.5f} | {r['p90_test_risk']:.5f} | {r['empirical_control_rate']:.2%} |"
                )
        lines.append("")

    lines.extend(["### 探索性跨分布阈值迁移（Hard-201 → frozen200，逐排列独立标定）", "", "| 方法 | Target α | N_cal_groups | Mean Thr | Mean Cov | Mean Risk | Below-α Rate |", "|---|---:|---:|---:|---:|---:|---:|"])
    for mn, rows in m1["exploratory_Hard201_to_frozen200_transfer"].items():
        for r in rows:
            lines.append(
                f"| `{mn}` | {r['target_risk']:.2f} | {r['n_cal_groups']} | {r['mean_threshold']:.4f} | {r['mean_coverage']:.4f} | {r['mean_test_risk']:.5f} | {r['empirical_transfer_below_alpha_rate']:.2%} |"
            )

    lines.extend(["", "---", "", "## Module 2 (WP-7)：ModelSwitch (AAAI 2026) 忠实复现、FC-ESR 与等风险最小成本前沿", ""])
    m2 = report["module2_modelswitch_and_frontier"]
    for ds_name in ("Hard-201", "frozen200"):
        lines.extend([f"### {ds_name} · ModelSwitch 对比与错误共识早停率 (FC-ESR)", "", "| 策略 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% | EarlyStop% | ES Err% | FC-ESR |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        all_pts = m2["cost_at_matched_risk_and_fcesr"][ds_name]["all_points"]
        for r in all_pts:
            if r["family"] in ("ModelSwitch", "ModelSwitch+Verifier", "ESC", "ASC", "Ungated_SC") or r["config"].endswith("_t0.5_TPCS"):
                lines.append(
                    f"| `{r['config']}` | {r['avg_k']:.2f} | {r['avg_tok']:,.1f} | {r['acc']:.4f} | {r['aurc']:.5f} | {r['eaurc']:.5f} | {r['risk_at_coverage']['0.80']:.5f} | {r['early_stop_rate']:.2%} | {r['early_stop_error_rate']:.2%} | {r['fc_esr']:.4f} |"
                )
        lines.extend(["", f"### {ds_name} · Cost-at-Matched-Risk@80%（带 Acc 下限约束）", ""])
        c_tbl = m2["cost_at_matched_risk_and_fcesr"][ds_name]["cost_at_matched_risk80_with_acc_floor"]
        for a_k, fams in c_tbl.items():
            lines.append(f"- **Target Risk@80% ≤ `{a_k}`**:")
            for fam, fd in sorted(fams.items()):
                if fd["feasible"]:
                    lines.append(f"  - `{fam}`: min AvgTok=`{fd['min_avg_tok']:,.1f}` (`{fd['config']}`, Acc=`{fd['acc']:.4f}`, Risk@80%=`{fd['risk']:.5f}`)")
                else:
                    lines.append(f"  - `{fam}`: *Infeasible*")
        lines.append("")

    lines.extend(["---", "", "## Module 3 (WP-8)：严格 2×2 解耦消融、PACT-Lite 锁定与分层校准", ""])
    m3 = report["module3_2x2_pact_lite_calib"]
    for ds_name in ("Hard-201", "frozen200"):
        lines.extend([f"### {ds_name} · 2×2 消融（控制生成器池与验证信号）", ""])
        for vname, vd in m3["ablation_2x2"][ds_name].items():
            lines.extend([f"#### 验证信号：`{vname}`", "| 格子 (Gate × Vote) | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |", "|---|---:|---:|---:|---:|---:|---:|"])
            for cname, cs in vd["cells"].items():
                lines.append(
                    f"| `{cname}` | {cs['avg_tok']:,.1f} | {cs['acc']:.4f} | {cs['aurc']:.5f} | {cs['eaurc']:.5f} | {cs['risk_at_coverage']['0.80']:.5f} | {cs['fc_esr']:.4f} |"
                )
            lines.append("")

    lines.extend(["### PACT-Lite 开发集（Hard-201）选型与 7 组配置汇总", "", "| 数据集 | 候选方案 | Avg Tok | Acc | AURC | E-AURC | Risk@80% |", "|---|---|---:|---:|---:|---:|---:|"])
    for ds_name, dd in m3["pact_lite_7configs"].items():
        for clbl, cs in dd["candidates"].items():
            lines.append(
                f"| `{ds_name}` | `{clbl}` | {cs['avg_tok']:,.1f} | {cs['acc']:.4f} | {cs['aurc']:.5f} | {cs['eaurc']:.5f} | {cs['risk_at_coverage']['0.80']:.5f} |"
            )
    lines.extend(["", "### Tier-Conditioned 后校准（Hard-201 拟合 → frozen200 零调参迁移）", "", "| 方案 | 校准模式 | AURC | E-AURC | Risk@80% | ECE | Brier |", "|---|---|---:|---:|---:|---:|---:|"])
    for clbl, cd in m3["tier_conditioned_calibration_frozen200"].items():
        for mode_k in ("raw", "global_platt_transfer", "tier_conditioned_platt_transfer"):
            cs = cd[mode_k]
            lines.append(
                f"| `{clbl}` | `{mode_k}` | {cs['aurc']:.5f} | {cs['eaurc']:.5f} | {cs['risk_at_coverage']['0.80']:.5f} | {cs['ece']:.5f} | {cs['brier']:.5f} |"
            )

    lines.extend(["", "---", "", "## Module 4 (WP-9)：ReasonFlux-PRM-1.5B & 7B 同轨迹同硬件实测对照", ""])
    m4 = report["module4_reasonflux_prm"]
    if not m4.get("available"):
        lines.append(f"- *{m4.get('reason')}*")
    else:
        if m4.get("same_gpu_latency_benchmark"):
            lines.append(f"- **同硬件延迟基准**：`{json.dumps(m4['same_gpu_latency_benchmark'], ensure_ascii=False)}`")
            lines.append("")
        for ds_name, dd in m4["datasets"].items():
            lines.extend([f"### {ds_name}", "", "#### 单轨迹判别与延迟", "| 验证器 | N | AUROC | ECE | Brier | Mean Latency (ms) |", "|---|---:|---:|---:|---:|---:|"])
            for vn, tc in dd["trace_level"].items():
                lines.append(f"| `{vn}` | {tc['n']} | {tc['auroc']} | {tc['ece']:.5f} | {tc['brier']:.5f} | {tc['mean_latency_ms']} |")
            lines.extend(["", "#### 接入 PACT 路由器端到端对比", "| 验证器 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% |", "|---|---:|---:|---:|---:|---:|---:|"])
            for vn, rc in dd["routing_level"].items():
                lines.append(
                    f"| `{vn}` | {rc['avg_k']:.2f} | {rc['avg_tok']:,.1f} | {rc['acc']:.4f} | {rc['aurc']:.5f} | {rc['eaurc']:.5f} | {rc['risk_at_coverage']['0.80']:.5f} |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PACT Phase 2 upgrade suite (WP-6..WP-9).")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = _load_all_datasets()
    print(f"[pact-p2] loaded datasets ({time.time() - t0:.1f}s)", flush=True)

    m1 = _run_module1_fixed_ltt(datasets, n_perms=args.n_perms, seed=args.seed)
    print(f"[pact-p2] Module 1 (WP-6 fixed LTT) done ({time.time() - t0:.1f}s)", flush=True)

    m2 = _run_module2_modelswitch_and_matched_risk_cost(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact-p2] Module 2 (WP-7 ModelSwitch + Cost@Risk) done ({time.time() - t0:.1f}s)", flush=True)

    m3 = _run_module3_2x2_pact_lite_and_tier_calib(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact-p2] Module 3 (WP-8 2x2 + PACT-Lite + TierCalib) done ({time.time() - t0:.1f}s)", flush=True)

    m4 = _run_module4_reasonflux_prm(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact-p2] Module 4 (WP-9 ReasonFlux-PRM) done ({time.time() - t0:.1f}s)", flush=True)

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "module1_fixed_ltt": m1,
        "module2_modelswitch_and_frontier": m2,
        "module3_2x2_pact_lite_calib": m3,
        "module4_reasonflux_prm": m4,
    }
    (OUT_DIR / "pact_phase2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "PACT_PHASE2_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[pact-p2] wrote {OUT_DIR / 'PACT_PHASE2_REPORT.md'} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
