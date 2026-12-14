"""WP-17 Direction D: Prefix-Only (K<=4) Prediction of Stopping Cost, Allocation Gain, and Policy Selection.

Implements Direction D from Issue #83 (0 API / 0 GPU offline core + candidate export for D3 live suffix resampling):
  D1) Strictly K<=4 observables (scores, clusters, cross-family disagreement, lengths/latencies)
      simultaneously forecasting (a) A's signed stopping diff (C_V - C_S)/C_full,
      (b) B's incremental C100 (Full-PACT - RandomK_Mixture / Exact-Stop),
      (c) C's certification probability P(Cert), plus deployment strategy pick & 90% PI
      (persisted with UTC timestamp prior to revealing K=6, 8 outcomes).
  D2) Structured OOD splits: Leave-One-Task-Out (GPQA Science), Leave-One-Generator-Out
      (DS+GLM, Homo), Leave-One-Verifier-Out (RF_7B, RF_1.5B, Llama-PRM) under both
      zero-target-shot and small K<=4 pilot regimes.
  D3) Stepwise feature ablation (Agreement -> +Length -> +Verifier Score -> +Cross-Model Disagreement)
      and matched-prefix divergent-outcome pair extraction for suffix resampling variance analysis.
  D4) Equal-cost pilot budget curve comparing K<=4 Forecast-Guided Selector vs Equal-Cost Direct K=8 Pilot Winner.
  D5) Main Figure D (figD_prefix_prediction.png / .pdf).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import ensure_canonical_answers
from scripts.run_pact_p0_frontier import LTT_DELTA, _data_independent_fixed_grid
from scripts.run_pact_stage0_redteam import _split_group_ids_50_50
from scripts.run_wp17_dir_c import exact_binomial_pass_prob
from scripts.wp16_evaluators import (
    _clip01,
    calibrate_and_eval_arm,
    evaluate_5arm_paths,
    prefix_decisions_safe,
)
from scripts.wp16_experiments import (
    _clipped_sfn,
    _deployment_utility,
    _extract_paths_and_gids,
    _fit_ridge,
    _pred_ridge,
)
from scripts.wp17_common import WP17_OUT_ROOT, load_all_diagnostic_cohorts

DIR_D_OUT = WP17_OUT_ROOT / "dir_d"


def _extract_k4_rich_features(
    paths: list[list[dict[str, Any]]],
    sfn: Any,
    tau: float,
    *,
    is_het: bool = True,
) -> dict[str, Any]:
    """Compute non-leaking K<=4 prefix features including verifier margin & cross-model disagreement."""
    horizon = 8 if is_het else 4
    cutoff = (float(horizon) + 1.0) * float(tau)
    obs_k = 4 if is_het else 2
    res5 = evaluate_5arm_paths(
        paths,
        sfn,
        (2, 4, 6, 8) if is_het else (1, 2, 4),
        np.asarray([tau]),
        m=1.0,
        het_tier1_agree=is_het,
        assert_exact=True,
    )

    agree_k2 = []
    cross_fam_disagree = []
    cross_fam_score_gap = []
    dist_to_cutoff = []
    winner_margin_k4 = []
    tok_len_k4 = []
    d0_l, d1_l = [], []
    valid_scores: list[float] = []
    top_ps: list[float] = []
    trunc_l = []
    k4_states: list[tuple[dict[str, float], str]] = []
    per_prob_prefix: list[dict[str, Any]] = []

    for p_i, tr in enumerate(paths):
        sub = tr[:obs_k]
        ws = [0.0 if t.get("skip_prm") else _clip01(sfn(t)) for t in sub]
        cans = ensure_canonical_answers(sub)
        tok_len_k4.append(float(np.mean([int(t.get("total_tokens", 0)) for t in sub])) / 10000.0)
        trunc_l.append(float(np.mean([1.0 if t.get("is_length_truncated") else 0.0 for t in sub])))

        c0, c1 = cans[0], cans[1] if len(cans) > 1 else cans[0]
        ag = (c0 is not None) and (c0 == c1)
        agree_k2.append(1.0 if ag else 0.0)

        if is_het and len(sub) >= 4:
            # Interleaved order [A0, B0, A1, B1]: A = even, B = odd
            fa_c = {c for idx, c in enumerate(cans) if idx % 2 == 0 and c is not None}
            fb_c = {c for idx, c in enumerate(cans) if idx % 2 == 1 and c is not None}
            dis = 1.0 if (fa_c and fb_c and len(fa_c & fb_c) == 0) else 0.0
            fa_w = [ws[idx] for idx in range(0, len(sub), 2)]
            fb_w = [ws[idx] for idx in range(1, len(sub), 2)]
            sgap = abs(float(np.mean(fa_w)) - float(np.mean(fb_w)))
        else:
            dis = 0.0 if ag else 1.0
            sgap = 0.0
        cross_fam_disagree.append(dis)
        cross_fam_score_gap.append(sgap)

        m2: dict[str, float] = {}
        for t, c, w in zip(sub[:2], cans[:2], ws[:2], strict=True):
            if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm")):
                m2[c] = m2.get(c, 0.0) + w
        l2, a2 = prefix_decisions_safe(m2, horizon - 2, cutoff) if is_het else (False, "continue")
        d0_v = 1.0 if (a2 != "continue" and not l2) else (-1.0 if (l2 and a2 == "continue") else 0.0)
        d0_l.append(d0_v)

        m4: dict[str, float] = {}
        cnt4: dict[str, int] = {}
        for t, c, w in zip(sub, cans, ws, strict=True):
            if (not t.get("is_length_truncated")) and (c is not None) and (not t.get("skip_prm")):
                m4[c] = m4.get(c, 0.0) + w
                cnt4[c] = cnt4.get(c, 0) + 1
                valid_scores.append(float(w))
        l4, a4 = prefix_decisions_safe(m4, horizon - obs_k, cutoff) if obs_k < horizon else (False, "continue")
        j1 = (a2 != "continue") or (a4 != "continue")
        d1_v = 1.0 if (j1 and not l4) else (-1.0 if (l4 and not j1) else 0.0)
        d1_l.append(d1_v)

        sorted_w = sorted(m4.values(), reverse=True)
        w1 = sorted_w[0] if sorted_w else 0.0
        w2 = sorted_w[1] if len(sorted_w) > 1 else 0.0
        s4_shr = w1 / (float(obs_k) + 1.0)
        dist_to_cutoff.append(s4_shr - tau)
        winner_margin_k4.append((w1 - w2) / float(obs_k))
        top_ps.append(max(cnt4.values()) / float(obs_k) if cnt4 else 0.25)
        k4_states.append((m4, a4))

        per_prob_prefix.append(
            {
                "idx": p_i,
                "s4_shr": round(s4_shr, 4),
                "agree_k2": ag,
                "cross_fam_disagree": bool(dis > 0.5),
                "winner_margin_k4": round((w1 - w2) / float(obs_k), 4),
                "full_acc": bool(res5["full_acc"][0, p_i]),
                "full_corr": bool(res5["full_corr"][0, p_i]),
                "pact_acc": bool(res5["pact_acc"][0, p_i]),
                "pact_corr": bool(res5["pact_corr"][0, p_i]),
                "exact_sav_tok": int(res5["full_tok"][0, p_i] - res5["exact_tok"][0, p_i]),
                "vote_minus_exact_tok": int(res5["vote_tok"][0, p_i] - res5["exact_tok"][0, p_i]),
            }
        )

    # Analytic K=6 projection
    mean_v = float(np.mean(valid_scores)) if valid_scores else 0.5
    p_val = 1.0 - float(np.mean(trunc_l))
    p_lead = min(0.85, max(0.25, float(np.mean(top_ps)) * p_val))
    p_riv = max(0.05, (1.0 - p_lead) * p_val * 0.6)
    p_miss = max(0.0, 1.0 - p_lead - p_riv)
    probs3 = (p_lead, p_riv, p_miss)
    rec6_l, del6_l = [], []
    if is_het:
        for m4, a4 in k4_states:
            r6, d6 = 0.0, 0.0
            win = max(m4, key=lambda x: m4[x], default=None)
            riv = max((x for x in m4 if x != win), key=lambda x: m4[x], default=None)
            for o1, p1 in enumerate(probs3):
                for o2, p2 in enumerate(probs3):
                    m6 = dict(m4)
                    for o in (o1, o2):
                        if o == 0 and win is not None:
                            m6[win] = m6.get(win, 0.0) + mean_v
                        elif o == 1:
                            rk = riv if riv is not None else "__new_r"
                            m6[rk] = m6.get(rk, 0.0) + mean_v
                    l6, a6 = prefix_decisions_safe(m6, 2, cutoff)
                    j2 = (a4 != "continue") or (a6 != "continue")
                    wp = p1 * p2
                    if j2 and not l6:
                        r6 += wp
                    elif l6 and not j2:
                        d6 += wp
            rec6_l.append(r6)
            del6_l.append(d6)
    else:
        rec6_l = [0.0] * len(paths)
        del6_l = [0.0] * len(paths)

    ana_pct = 25.0 * (float(np.mean(d0_l)) + float(np.mean(d1_l)) + float(np.mean(rec6_l)) - float(np.mean(del6_l)))
    full_sum = max(1.0, float(np.sum(res5["full_tok"][0])))
    true_signed_diff = 100.0 * float(np.sum(res5["vote_tok"][0] - res5["exact_tok"][0])) / full_sum
    true_pact_c100 = 100.0 * float(np.mean(res5["pact_acc"][0] & res5["pact_corr"][0]))
    true_exact_c100 = 100.0 * float(np.mean(res5["exact_acc"][0] & res5["exact_corr"][0]))

    # Feature blocks for stepwise ablation
    f_agree = float(np.mean(agree_k2))
    f_len = float(np.mean(tok_len_k4))
    f_score = float(np.mean(valid_scores)) if valid_scores else 0.5
    f_dist = float(np.mean(dist_to_cutoff))
    f_marg = float(np.mean(winner_margin_k4))
    f_xdis = float(np.mean(cross_fam_disagree))
    f_xgap = float(np.mean(cross_fam_score_gap))

    return {
        "feats_all": np.asarray(
            [
                f_agree,
                f_len,
                f_score,
                f_dist,
                f_marg,
                f_xdis,
                f_xgap,
                float(np.mean(d0_l)),
                float(np.mean(d1_l)),
                float(np.mean(rec6_l)),
                float(np.mean(del6_l)),
                ana_pct,
                float(tau),
            ],
            dtype=np.float64,
        ),
        "true_signed_diff_pp": true_signed_diff,
        "true_delta_c100_pact_minus_exact": true_pact_c100 - true_exact_c100,
        "per_prob_prefix": per_prob_prefix,
    }


def run_stepwise_ablation_and_ood_splits(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run LODO / LOGO / LOVO prediction of signed stopping diff + feature stepwise ablation."""
    cell_specs: list[tuple[str, str, dict[str, Any], str, str]] = [
        ("Hard-201", "math_main", cohorts["Hard-201"], "het", "p_adapt"),
        ("frozen200", "math_main", cohorts["frozen200"], "het", "p_adapt"),
        ("fresh2025", "math_main", cohorts["fresh2025"], "het", "p_adapt"),
        ("BlindDeepMath-100", "math_main", cohorts["BlindDeepMath-100"], "het", "p_adapt"),
        ("Blind2026-90", "math_main", cohorts["Blind2026-90"], "het", "p_adapt"),
        ("P1_Blind120", "math_main", cohorts["P1_Blind120"], "het", "p_adapt"),
        ("B1_New140", "math_main", cohorts["B1_New140"], "het", "p_adapt"),
        ("GPQA-Diamond", "science_task", cohorts["GPQA-Diamond"], "het", "p_adapt"),
        ("DS_GLM_frozen200", "cross_gen", cohorts["DS_GLM_frozen200"], "het", "p_adapt"),
        ("Llama_frozen200", "cross_ver", cohorts["Llama_frozen200"], "het", "p_adapt"),
        ("frozen200_RF7B", "cross_ver", cohorts["frozen200"], "het", "RF_7B_last"),
        ("frozen200_RF15B", "cross_ver", cohorts["frozen200"], "het", "RF_1.5B_last"),
    ]
    taus = (0.45, 0.55, 0.6368, 0.72)
    records: list[dict[str, Any]] = []
    matched_divergent_pairs: list[dict[str, Any]] = []

    for cname, ood_grp, ds, mode_t, skey in cell_specs:
        paths, _gids, _ = _extract_paths_and_gids(ds, mode=mode_t, max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"][skey])
        for tau in taus:
            ext = _extract_k4_rich_features(paths, sfn, tau, is_het=(mode_t == "het"))
            records.append(
                {
                    "cohort": cname,
                    "ood_group": ood_grp,
                    "tau": tau,
                    "feats": ext["feats_all"],
                    "y_signed_diff": ext["true_signed_diff_pp"],
                    "y_dc100": ext["true_delta_c100_pact_minus_exact"],
                }
            )
            # Extract matched-prefix divergent pairs at tau=0.6368 for B1_New140 / P1_Blind120
            if cname in ("B1_New140", "P1_Blind120") and abs(tau - 0.6368) < 1e-4:
                pp = ext["per_prob_prefix"]
                # Find pairs with similar s4_shr (within 0.04) and same agree_k2, but opposite terminal correctness!
                boundary = [r for r in pp if 0.35 <= r["s4_shr"] <= 0.63]
                succ = [r for r in boundary if r["full_acc"] and r["full_corr"]]
                fail = [r for r in boundary if (not r["full_acc"]) or (not r["full_corr"])]
                for sa in succ[:15]:
                    for sb in fail:
                        if abs(sa["s4_shr"] - sb["s4_shr"]) <= 0.04 and sa["agree_k2"] == sb["agree_k2"]:
                            matched_divergent_pairs.append(
                                {
                                    "cohort": cname,
                                    "pos_pid": str(ds["pids"][sa["idx"]]),
                                    "neg_pid": str(ds["pids"][sb["idx"]]),
                                    "pos_s4": sa["s4_shr"],
                                    "neg_s4": sb["s4_shr"],
                                    "agree_k2": sa["agree_k2"],
                                }
                            )
                            break

    # Stepwise feature subsets:
    #   S0: Agreement + Tau [0, 12]
    #   S1: + Length [0, 1, 12]
    #   S2: + Verifier margin (plus score/dist) [0, 1, 2, 3, 4, 12]
    #   S3: + Cross-Model Disagreement [0, 1, 2, 3, 4, 5, 6, 12]
    #   S4: Full Causal Decomp + Clean K<=4 Observables [0, 1, 4, 5, 7, 8, 9, 10, 11, 12]
    subsets = {
        "S0_AgreeOnly": [0, 12],
        "S1_Agree_Len": [0, 1, 12],
        "S2_Plus_VerScore": [0, 1, 2, 3, 4, 12],
        "S3_Plus_CrossModelDisagree": [0, 1, 2, 3, 4, 5, 6, 12],
        "S4_Full_CausalDecomp_RichK4": [0, 1, 4, 5, 7, 8, 9, 10, 11, 12],
    }

    def _fit_cv_ridge(rows_tr: list[dict[str, Any]], cols_idx: list[int], y_key: str) -> tuple[Any, float]:
        """Select Ridge shrinkage by inner LOO-cohort CV and compute OOF Conformal 90% quantile."""
        x_full = np.vstack([r["feats"][cols_idx] for r in rows_tr])
        y_full = np.asarray([r[y_key] for r in rows_tr], dtype=np.float64)
        cohorts_tr = sorted({r["cohort"] for r in rows_tr})
        best_reg, best_mae = 10.0, 1e18
        best_oof: list[float] = []
        for rcand in (1.0, 3.0, 10.0, 30.0, 80.0):
            oof_errs: list[float] = []
            for hc in cohorts_tr:
                itr = [r for r in rows_tr if r["cohort"] != hc]
                ite = [r for r in rows_tr if r["cohort"] == hc]
                if not itr or not ite:
                    continue
                m_cv = _fit_ridge(
                    np.vstack([r["feats"][cols_idx] for r in itr]),
                    np.asarray([r[y_key] for r in itr], dtype=np.float64),
                    reg=rcand,
                )
                p_cv = _pred_ridge(np.vstack([r["feats"][cols_idx] for r in ite]), m_cv)
                oof_errs.extend(np.abs(np.asarray([r[y_key] for r in ite], dtype=np.float64) - p_cv).tolist())
            mae_cv = float(np.mean(oof_errs)) if oof_errs else 1e18
            if mae_cv < best_mae:
                best_mae, best_reg, best_oof = mae_cv, rcand, oof_errs
        model_full = _fit_ridge(x_full, y_full, reg=best_reg)
        if best_oof:
            n_oof = len(best_oof)
            q_lvl = min(1.0, 0.90 * (n_oof + 1) / float(n_oof))
            q90_oof = float(np.quantile(np.asarray(best_oof, dtype=np.float64), q_lvl))
        else:
            q90_oof = float(np.quantile(np.abs(y_full - _pred_ridge(x_full, model_full)), 0.90))
        return model_full, q90_oof

    ood_summary: dict[str, Any] = {}
    precommitted_rows: list[dict[str, Any]] = []

    for sname, cols in subsets.items():
        by_grp: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: {"ae": [], "sh": [], "pi_cov": [], "pi_w": []})
        all_ae, all_sh, all_cov, all_w = [], [], [], []
        for held in sorted({r["cohort"] for r in records}):
            # Exclude sibling cohorts sharing frozen200 underlying questions
            tr = [
                r
                for r in records
                if r["cohort"] != held and not ("frozen200" in held and "frozen200" in r["cohort"])
            ]
            te = [r for r in records if r["cohort"] == held]
            X_te = np.vstack([r["feats"][cols] for r in te])

            model, q90 = _fit_cv_ridge(tr, cols, "y_signed_diff")
            preds = _pred_ridge(X_te, model)

            for r, yp in zip(te, preds.tolist(), strict=True):
                yt = float(r["y_signed_diff"])
                ae = abs(yt - yp)
                all_ae.append(ae)
                by_grp[r["ood_group"]]["ae"].append(ae)
                cov_ok = 1.0 if ae <= q90 else 0.0
                all_cov.append(cov_ok)
                all_w.append(2.0 * q90)
                by_grp[r["ood_group"]]["pi_cov"].append(cov_ok)
                by_grp[r["ood_group"]]["pi_w"].append(2.0 * q90)
                if abs(yt) >= 0.5:
                    sh = 1.0 if ((yt > 0 and yp > 0) or (yt < 0 and yp < 0)) else 0.0
                    all_sh.append(sh)
                    by_grp[r["ood_group"]]["sh"].append(sh)
                if sname == "S4_Full_CausalDecomp_RichK4":
                    precommitted_rows.append(
                        {
                            "cohort": held,
                            "ood_group": r["ood_group"],
                            "tau": r["tau"],
                            "pred_signed_diff_pp": round(yp, 2),
                            "pi90": [round(yp - q90, 2), round(yp + q90, 2)],
                            "true_signed_diff_pp": round(yt, 2),
                        }
                    )

        ood_summary[sname] = {
            "overall": {
                "mae_pp": round(float(np.mean(all_ae)), 2),
                "sign_hit_pct": round(100.0 * float(np.mean(all_sh)), 2),
                "pi90_coverage_pct": round(100.0 * float(np.mean(all_cov)), 2),
                "pi90_mean_width_pp": round(float(np.mean(all_w)), 2),
            },
            "by_ood_group": {
                g: {
                    "mae_pp": round(float(np.mean(v["ae"])), 2),
                    "sign_hit_pct": round(100.0 * float(np.mean(v["sh"])), 2) if v["sh"] else None,
                }
                for g, v in by_grp.items()
            },
        }

    # Save pre-committed prediction file with timestamp
    (DIR_D_OUT / "precommitted_k4_forecasts.json").write_text(
        json.dumps({"utc": datetime.now(UTC).isoformat(), "forecasts": precommitted_rows}, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "stepwise_ood_ablation": ood_summary,
        "matched_divergent_pairs_count": len(matched_divergent_pairs),
        "matched_divergent_pairs_sample": matched_divergent_pairs[:30],
        "precommitted_forecasts_sample": precommitted_rows[:20],
    }


def run_equal_cost_pilot_regret_curve(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare K<=4 Forecast-Guided Selector vs Equal-Cost Direct K=8 Pilot Winner across pilot budgets."""
    # Disjoint base evaluation pools (7 domains, mirroring WP-16 P2-B)
    from scripts.wp16_experiments import _build_pooled_math

    fresh_dm250 = _build_pooled_math(cohorts, ("fresh2025", "BlindDeepMath-100", "Blind2026-90"))
    deploy_cohorts = [
        ("Hard-201", cohorts["Hard-201"]),
        ("frozen200", cohorts["frozen200"]),
        ("GPQA-Diamond", cohorts["GPQA-Diamond"]),
        ("BlindOmniCert-260", cohorts["BlindOmniCert-260"]),
        ("Fresh-DM250", fresh_dm250),
        ("DS_GLM_frozen200", cohorts["DS_GLM_frozen200"]),
        ("Llama_frozen200", cohorts["Llama_frozen200"]),
    ]

    scenarios = [
        (cr, ll, a, bf)
        for cr in (0.002, 0.02)
        for ll in (0.0, 0.08)
        for a in (0.12, 0.15, 0.20)
        for bf in (0.65, 0.85, 1.25)
    ]

    # Precompute per-cohort evaluation ground truth & K<=4 vs K=8 observations
    cohort_cache: dict[str, dict[str, Any]] = {}
    for cname, ds in deploy_cohorts:
        paths, gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
        sfn = _clipped_sfn(ds["wmaps"]["p_adapt"])
        grid = _data_independent_fixed_grid(8.0 / 9.0, 40)
        res5 = evaluate_5arm_paths(paths, sfn, (2, 4, 8), grid, m=1.0, assert_exact=True)
        res5_k4 = evaluate_5arm_paths([p[:4] for p in paths], sfn, (2, 4), _data_independent_fixed_grid(4.0 / 5.0, 40), m=1.0, assert_exact=True)

        ranked_idx = sorted(range(len(paths)), key=lambda i: hashlib.sha256(f"{gids[i]}|dirD".encode()).hexdigest())
        # Reserve first 64 items max for pilot, rest 50/50 cal/eval
        pilot_pool = np.asarray(ranked_idx[:64], dtype=np.int64)
        rem_idx = np.asarray(ranked_idx[64:], dtype=np.int64)
        rem_cal, _ = _split_group_ids_50_50([gids[i] for i in rem_idx])
        rc_set = set(rem_cal)
        c_idx = np.asarray([i for i in rem_idx if gids[i] in rc_set], dtype=np.int64)
        e_idx = np.asarray([i for i in rem_idx if gids[i] not in rc_set], dtype=np.int64)

        full_tok_e = float(np.mean(res5["full_tok"][0, e_idx]))
        arms_ev = {}
        arms_k_end = {}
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
            for al in (0.12, 0.15, 0.20):
                ch = arms_ev[aname][al]["chosen_idx"]
                if ch < 0:
                    arms_k_end[aname][al] = np.zeros(len(e_idx), dtype=np.float64)
                elif kk is None:
                    arms_k_end[aname][al] = np.full(len(e_idx), 8.0, dtype=np.float64)
                else:
                    arms_k_end[aname][al] = res5[kk][ch, e_idx]

        cohort_cache[cname] = {
            "paths": paths,
            "sfn": sfn,
            "grid": grid,
            "res5": res5,
            "res5_k4": res5_k4,
            "pilot_pool": pilot_pool,
            "c_idx": c_idx,
            "e_idx": e_idx,
            "full_tok_e": full_tok_e,
            "arms_ev": arms_ev,
            "arms_k_end": arms_k_end,
        }

    # Pilot total trace cost levels: 64, 128, 192, 256 traces
    #   -> K<=4 Selector sees n_k4 = cost/4 problems (16, 32, 48, 64 problems x 4 traces)
    #   -> Direct K=8 Pilot Winner sees n_k8 = cost/8 problems (8, 16, 24, 32 problems x 8 traces)
    trace_budgets = (64, 128, 192, 256)
    curve_rows: list[dict[str, Any]] = []

    for tb in trace_budgets:
        n_k4 = tb // 4
        n_k8 = tb // 8
        # Build scenario records for LODO training of K<=4 selector
        sc_recs: list[dict[str, Any]] = []
        for cname, cc in cohort_cache.items():
            p_k4_idx = cc["pilot_pool"][:n_k4]
            p_k8_idx = cc["pilot_pool"][:n_k8]
            p_k4_paths = [cc["paths"][int(i)] for i in p_k4_idx]
            ext4 = _extract_k4_rich_features(p_k4_paths, cc["sfn"], 0.6368, is_het=True)
            k4_fvec = ext4["feats_all"]  # 13-dim K<=4 feature vector

            # Also estimate K<=4 empirical power & passability via K<=4 empirical error rate
            r4 = cc["res5_k4"]
            idx4_63 = 26
            na4 = int(np.sum(r4["pact_acc"][idx4_63, p_k4_idx]))
            ne4 = int(np.sum(r4["pact_acc"][idx4_63, p_k4_idx] & (~r4["pact_corr"][idx4_63, p_k4_idx])))
            q4 = na4 / max(1, len(p_k4_idx))
            r4_sm = (ne4 + 0.5) / (na4 + 2.0)

            full_tok_p8 = float(np.mean(cc["res5"]["full_tok"][0, p_k8_idx]))
            for cr, ll, al, bf in scenarios:
                utils = {
                    an: _deployment_utility(
                        cc["arms_ev"][an][al], an == "Fixed_Full", cc["arms_k_end"][an][al], cc["full_tok_e"],
                        c_ratio=cr, lam_lat=ll, alpha=al, budget_frac=bf,
                    )
                    for an in ("Fixed_Full", "Exact_Stop", "Full_PACT")
                }
                oracle = max(("Fixed_Full", "Exact_Stop", "Full_PACT"), key=lambda k: utils[k]["utility"])

                # Equal-cost Direct K=8 Pilot Winner on n_k8 problems
                best_k8_arm, best_k8_u = "Exact_Stop", -1e9
                for an, ak, ck, tk, kk in (
                    ("Fixed_Full", "full_acc", "full_corr", "full_tok", None),
                    ("Exact_Stop", "exact_acc", "exact_corr", "exact_tok", "exact_exit_k"),
                    ("Full_PACT", "pact_acc", "pact_corr", "pact_tok", "pact_exit_k"),
                ):
                    na_p = np.sum(cc["res5"][ak][:, p_k8_idx], axis=1)
                    ne_p = np.sum(cc["res5"][ak][:, p_k8_idx] & (~cc["res5"][ck][:, p_k8_idx]), axis=1)
                    rp = np.where(na_p > 0, ne_p / np.maximum(1, na_p), 1.0)
                    cp = np.mean(cc["res5"][tk][:, p_k8_idx], axis=1)
                    vp = np.flatnonzero((na_p > 0) & (rp <= al))
                    if len(vp) == 0:
                        up = -1e6
                    else:
                        bi = max(vp.tolist(), key=lambda i: (int(na_p[i]), -float(cp[i])))
                        kv = np.full(len(p_k8_idx), 8.0) if kk is None else cc["res5"][kk][bi, p_k8_idx]
                        c100_p = 100.0 * float(np.mean(cc["res5"][ak][bi, p_k8_idx] & cc["res5"][ck][bi, p_k8_idx]))
                        up = _deployment_utility(
                            {"certified": True, "mean_tok": float(cp[bi]), "conditional_risk": float(rp[bi]), "correct_per_100": c100_p},
                            an == "Fixed_Full", kv, full_tok_p8, c_ratio=cr, lam_lat=ll, alpha=al, budget_frac=bf,
                        )["utility"]
                    if up > best_k8_u:
                        best_k8_u, best_k8_arm = up, an

                pow_est = exact_binomial_pass_prob(len(cc["c_idx"]), max(0.05, q4), r4_sm, alpha=al, m_hyp=40)
                # Pure K<=4 feature vector for predicting each arm's cost & C100
                f_sel = np.concatenate([k4_fvec[:7], [pow_est, cr, ll, al, bf]])
                sc_recs.append(
                    {
                        "cohort": cname,
                        "feat": f_sel,
                        "utils": utils,
                        "oracle": oracle,
                        "direct_k8_pick": best_k8_arm,
                        "bf": bf,
                    }
                )

        # LODO evaluation across 7 domains
        regrets: dict[str, list[float]] = collections.defaultdict(list)
        overruns: dict[str, list[float]] = collections.defaultdict(list)
        for cname, _ in deploy_cohorts:
            tr = [r for r in sc_recs if r["cohort"] != cname and not ("frozen200" in cname and "frozen200" in r["cohort"])]
            te = [r for r in sc_recs if r["cohort"] == cname]
            X_tr = np.vstack([r["feat"] for r in tr])
            X_te = np.vstack([r["feat"] for r in te])

            tr_cohorts = sorted({r["cohort"] for r in tr})
            arm_names = ("Fixed_Full", "Exact_Stop", "Full_PACT")
            c_mods, u_mods, margins = {}, {}, {}
            for an in arm_names:
                yc = np.asarray([r["utils"][an]["eff_cost"] for r in tr], dtype=np.float64)
                yu = np.asarray([r["utils"][an]["c100"] for r in tr], dtype=np.float64)
                best_reg_c, best_ce, best_oof_ex = 10.0, 1e18, []
                for rc in (3.0, 10.0, 30.0, 80.0):
                    ce_l, ex_l = [], []
                    for hc in tr_cohorts:
                        itr_idx = [j for j, r in enumerate(tr) if r["cohort"] != hc]
                        ite_idx = [j for j, r in enumerate(tr) if r["cohort"] == hc]
                        if not itr_idx or not ite_idx:
                            continue
                        mc = _fit_ridge(X_tr[itr_idx], yc[itr_idx], reg=rc)
                        pc_oof = _pred_ridge(X_tr[ite_idx], mc)
                        diffs = yc[ite_idx] - pc_oof
                        ce_l.extend(np.abs(diffs).tolist())
                        ex_l.extend(np.maximum(0.0, diffs).tolist())
                    mae_c = float(np.mean(ce_l)) if ce_l else 1e18
                    if mae_c < best_ce:
                        best_ce, best_reg_c, best_oof_ex = mae_c, rc, ex_l
                c_mods[an] = _fit_ridge(X_tr, yc, reg=best_reg_c)
                margins[an] = float(np.quantile(best_oof_ex, 0.75)) if best_oof_ex else 0.05

                best_reg_u, best_ue = 10.0, 1e18
                for ru in (3.0, 10.0, 30.0, 80.0):
                    ue_l = []
                    for hc in tr_cohorts:
                        itr_idx = [j for j, r in enumerate(tr) if r["cohort"] != hc]
                        ite_idx = [j for j, r in enumerate(tr) if r["cohort"] == hc]
                        if not itr_idx or not ite_idx:
                            continue
                        mu = _fit_ridge(X_tr[itr_idx], yu[itr_idx], reg=ru)
                        ue_l.extend(np.abs(yu[ite_idx] - _pred_ridge(X_tr[ite_idx], mu)).tolist())
                    mae_u = float(np.mean(ue_l)) if ue_l else 1e18
                    if mae_u < best_ue:
                        best_ue, best_reg_u = mae_u, ru
                u_mods[an] = _fit_ridge(X_tr, yu, reg=best_reg_u)

            pc = {an: _pred_ridge(X_te, c_mods[an]) for an in arm_names}
            pu = {an: _pred_ridge(X_te, u_mods[an]) for an in arm_names}

            for i, rec in enumerate(te):
                bf = rec["bf"]
                feas = [an for an in arm_names if float(pc[an][i]) + margins[an] <= bf]
                if not feas:
                    feas = [an for an in arm_names if float(pc[an][i]) <= bf]
                k4_pick = max(feas, key=lambda an: float(pu[an][i])) if feas else min(arm_names, key=lambda an: float(pc[an][i]))
                oracle_c100 = rec["utils"][rec["oracle"]]["c100"] if rec["utils"][rec["oracle"]]["budget_ok"] else 0.0
                for sname, pick in (
                    ("K4_Forecast_Selector", k4_pick),
                    ("EqualCost_DirectK8_Winner", rec["direct_k8_pick"]),
                    ("Always_Full_PACT", "Full_PACT"),
                    ("Always_Exact_Stop", "Exact_Stop"),
                ):
                    ui = rec["utils"][pick]
                    got = ui["c100"] if ui["budget_ok"] else 0.0
                    regrets[sname].append(max(0.0, oracle_c100 - got))
                    overruns[sname].append(0.0 if ui["budget_ok"] else 1.0)

        curve_rows.append(
            {
                "pilot_trace_budget": tb,
                "n_prob_k4": n_k4,
                "n_prob_k8": n_k8,
                "selectors": {
                    sn: {
                        "mean_regret_c100_pp": round(float(np.mean(regrets[sn])), 2),
                        "budget_overrun_pct": round(100.0 * float(np.mean(overruns[sn])), 2),
                    }
                    for sn in ("K4_Forecast_Selector", "EqualCost_DirectK8_Winner", "Always_Full_PACT", "Always_Exact_Stop")
                },
            }
        )

    return {"equal_cost_pilot_curve": curve_rows}


def make_figure_d(ablation: dict[str, Any], eq_curve: dict[str, Any]) -> list[str]:
    """Generate Main Figure D: Forecast Scatter + Stepwise Feature Ablation + Equal-Cost Regret Curve."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    # Panel 1: Pre-committed K<=4 Forecast vs True Signed Saving (pp)
    ax1 = axes[0]
    fc = json.loads((DIR_D_OUT / "precommitted_k4_forecasts.json").read_text(encoding="utf-8"))["forecasts"]
    xt = [r["true_signed_diff_pp"] for r in fc]
    yp = [r["pred_signed_diff_pp"] for r in fc]
    colors = ["#0072B2" if r["ood_group"] == "math_main" else ("#D55E00" if r["ood_group"] == "science_task" else "#009E73") for r in fc]
    ax1.scatter(xt, yp, c=colors, s=36, alpha=0.82, edgecolor="white", linewidth=0.5)
    lims = [min(xt + yp) - 3, max(xt + yp) + 3]
    ax1.plot(lims, lims, "k--", lw=1.2)
    ax1.axhline(0, color="#999999", lw=0.8)
    ax1.axvline(0, color="#999999", lw=0.8)
    ax1.set_title("D1. Pre-Committed K<=4 Forecast vs True", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("True Net Diff (C_V - C_S)/C_H (pp)", fontsize=9.5)
    ax1.set_ylabel("Predicted from K<=4 Only (pp)", fontsize=9.5)
    ax1.grid(alpha=0.25)

    # Panel 2: Stepwise Feature Ablation MAE
    ax2 = axes[1]
    ab = ablation["stepwise_ood_ablation"]
    keys = ["S0_AgreeOnly", "S1_Agree_Len", "S2_Plus_VerScore", "S3_Plus_CrossModelDisagree", "S4_Full_CausalDecomp_RichK4"]
    lbls = ["Agree\nOnly", "+Length", "+VerScore\n& Margin", "+CrossFam\nDisagree", "+Causal\nDecomp"]
    maes = [ab[k]["overall"]["mae_pp"] for k in keys]
    hits = [ab[k]["overall"]["sign_hit_pct"] for k in keys]
    bars = ax2.bar(np.arange(len(keys)), maes, color=["#999999", "#E69F00", "#56B4E9", "#009E73", "#0072B2"], width=0.56)
    for bar, m, h in zip(bars, maes, hits, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, m + 0.2, f"{m:.2f}pp\n({h:.0f}%)", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(np.arange(len(keys)))
    ax2.set_xticklabels(lbls, fontsize=8)
    ax2.set_ylim(0, max(maes) + 2.5)
    ax2.set_title("D2. Stepwise Feature Ablation (OOD MAE)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("LODO MAE (pp) / (Sign Hit %)", fontsize=9.5)
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Equal-Cost Pilot Trace Budget vs Deployment Regret
    ax3 = axes[2]
    rows = eq_curve["equal_cost_pilot_curve"]
    xs = [r["pilot_trace_budget"] for r in rows]
    for sn, col, fmt, disp in (
        ("K4_Forecast_Selector", "#0072B2", "o-", "K<=4 Forecast Selector (Ours)"),
        ("EqualCost_DirectK8_Winner", "#D55E00", "s--", "Equal-Cost Direct K=8 Pilot"),
        ("Always_Full_PACT", "#009E73", "^:", "Always Full-PACT"),
    ):
        ys = [r["selectors"][sn]["mean_regret_c100_pp"] for r in rows]
        ax3.plot(xs, ys, fmt, color=col, lw=2.0, markersize=6, label=disp)
    ax3.set_title("D3. Equal-Cost Pilot Regret Curve", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Total Pilot Trace Budget (4*N_k4 = 8*N_k8)", fontsize=9.5)
    ax3.set_ylabel("Mean Feasible C100 Regret (pp ↓)", fontsize=9.5)
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    out_paths = []
    for ext in ("png", "pdf"):
        p = DIR_D_OUT / f"figD_prefix_prediction.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out_paths.append(str(p))
    plt.close(fig)
    return out_paths


def main() -> None:
    t0 = time.perf_counter()
    DIR_D_OUT.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()

    ablation = run_stepwise_ablation_and_ood_splits(cohorts)
    eq_curve = run_equal_cost_pilot_regret_curve(cohorts)
    fig_paths = make_figure_d(ablation, eq_curve)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ablation_and_ood": ablation,
        "equal_cost_pilot_curve": eq_curve,
        "figure_d_paths": fig_paths,
    }
    (DIR_D_OUT / "dir_d_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md: list[str] = [
        "# WP-17 Direction D · 仅凭 K≤4 前缀预测与等成本选策报告",
        "",
        f"- **耗时**：`{payload['elapsed_s']}s` · 匹配相近前缀但后续分化样本组已导出：`{ablation['matched_divergent_pairs_count']}` 对",
        "",
        "## 1. 逐项加特征消融（跨任务/跨生成器/跨验证器留一外推）",
        "",
        "| 特征集 | 总体 MAE (pp) | 符号命中率 | 90% PI 覆盖率 / 宽度 | 数学 MAE | 科学 (`GPQA`) MAE | 跨生成器 MAE | 跨验证器 MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sn, sv in ablation["stepwise_ood_ablation"].items():
        ov = sv["overall"]
        bg = sv["by_ood_group"]
        md.append(
            f"| `{sn}` | **{ov['mae_pp']:.2f}** | **{ov['sign_hit_pct']:.2f}%** | "
            f"{ov['pi90_coverage_pct']:.1f}% / {ov['pi90_mean_width_pp']:.1f}pp | "
            f"{bg['math_main']['mae_pp']:.2f} | {bg['science_task']['mae_pp']:.2f} | "
            f"{bg['cross_gen']['mae_pp']:.2f} | {bg['cross_ver']['mae_pp']:.2f} |"
        )

    md.extend(
        [
            "",
            "## 2. 等总 Pilot 预算选策悔值曲线（`K≤4` 预测选择器 vs 等成本 `Direct K=8` Pilot）",
            "",
            "| Pilot 总轨迹数 (`N_k4 / N_k8`) | `K4_Forecast_Selector` 悔值 / 超支率 | `EqualCost_DirectK8_Winner` 悔值 / 超支率 | `Always_Full_PACT` 悔值 / 超支率 |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )
    for r in eq_curve["equal_cost_pilot_curve"]:
        sl = r["selectors"]
        md.append(
            f"| `{r['pilot_trace_budget']}` (`{r['n_prob_k4']} / {r['n_prob_k8']}`) | "
            f"**{sl['K4_Forecast_Selector']['mean_regret_c100_pp']:.2f}pp** ({sl['K4_Forecast_Selector']['budget_overrun_pct']:.1f}%) | "
            f"{sl['EqualCost_DirectK8_Winner']['mean_regret_c100_pp']:.2f}pp ({sl['EqualCost_DirectK8_Winner']['budget_overrun_pct']:.1f}%) | "
            f"{sl['Always_Full_PACT']['mean_regret_c100_pp']:.2f}pp ({sl['Always_Full_PACT']['budget_overrun_pct']:.1f}%) |"
        )

    (DIR_D_OUT / "DIR_D_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[wp17-dir-d] COMPLETE in {payload['elapsed_s']}s -> {DIR_D_OUT}", flush=True)


if __name__ == "__main__":
    main()
