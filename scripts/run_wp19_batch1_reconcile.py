"""WP19 Batch 1 Reconcile: Strict 3-Way GID-Disjoint Ref/Cal/Eval Evaluation & Min-Answered Floor Audit.

Strictly offline (0 API / 0 GPU). Uses ONLY frozen train-free arms on DevMath-711 (zero OOF leakage),
enforces pairwise GID-disjoint (Ref, Cal, Eval) ~ (211, 250, 250) across 20 folds, locks thresholds once on Cal,
evaluates once on Eval, and logs every per-fold raw record alongside paired Base->Odd lossless deltas.

Outputs under ``results/pact_wp19/batch1_reconcile/``:
  - ``batch1_reconcile.json``
  - ``batch1_three_way_per_fold.csv``
  - ``BATCH1_RECONCILE_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import datetime as dt
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    build_fixed40_grid,
    calibrate_ltt_arm_p0,
    evaluate_policy_grid_p0,
)
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.feasibility_model import (
    compute_min_answered_for_errors,
    fit_feasibility_predictor,
    make_three_way_group_split,
    predict_b_star_holdout_probability,
    predict_fixed_cap_three_way_eval,
)
from ricl_experiment.pact.phase_diagram import compute_min_feasible_budget_point
from ricl_experiment.pact.stopping_theory import evaluate_lossless_odd_certificate_general_p0
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "batch1_reconcile"
ALPHA = 0.15
GAMMA = 80.0
BUDGET_FRAC = 0.65
N_HYP = 320
N_FOLDS = 20

ARM_ORDER: tuple[str, ...] = (
    "P",
    "Odd8",
    "Stable",
    "S_Odd8",
    "K2_then_Exact8",
    "K2_then_Exact8_Odd",
    "K6",
    "K6_Odd",
)
LOSSLESS_PAIRS: tuple[tuple[str, str], ...] = (
    ("P", "Odd8"),
    ("Stable", "S_Odd8"),
    ("K2_then_Exact8", "K2_then_Exact8_Odd"),
    ("K6", "K6_Odd"),
)


def _brier(preds: Sequence[float], obs: Sequence[bool]) -> float | None:
    if not preds:
        return None
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    return round(float(np.mean((p - y) ** 2)), 4)


def _mae(preds: Sequence[float], obs: Sequence[float]) -> float | None:
    if not preds:
        return None
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    return round(float(np.mean(np.abs(p - y))), 4)


def _build_train_free_arms(pool: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    paths = pool["paths"]
    scores = pool["scores"]
    pids = pool["pids"]
    refs = pool["refs"]
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    kw = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

    arm_p = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "P", het_tier1_agree=True, **kw)
    arm_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "S", het_tier1_agree=True, **kw)
    arm_k2 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "K2_then_Exact_Stop", het_tier1_agree=True, **kw)
    arm_k6 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6), 6, taus6, "Exact_Stop", het_tier1_agree=True, **kw)
    return {
        "P": arm_p,
        "Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus8, parent_policy_name="P", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_p, arm_label="Odd8", **kw
        ),
        "Stable": arm_s,
        "S_Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_s, arm_label="S_Odd8", **kw
        ),
        "K2_then_Exact8": arm_k2,
        "K2_then_Exact8_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_k2, arm_label="K2_then_Exact8_Odd", **kw
        ),
        "K6": arm_k6,
        "K6_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6),
            odd_checkpoints=(3, 5), base_parent_arm=arm_k6, arm_label="K6_Odd", **kw
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = load_devmath711_strict(wmap_key="p_adapt")
    gids: list[str] = list(pool["gids"])
    k8_vec = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in pool["paths"]], dtype=np.float64)
    arms = _build_train_free_arms(pool)

    # 1. Analytical min-answered floor audit
    min_answered = compute_min_answered_for_errors(alpha=ALPHA, delta=LTT_DELTA, n_hypotheses=N_HYP, max_errors=3)
    if min_answered != {0: 50, 1: 66, 2: 79, 3: 91}:
        raise AssertionError(f"Unexpected min answered floor for M=320: {min_answered}")
    min_answered_m80 = compute_min_answered_for_errors(alpha=ALPHA, delta=LTT_DELTA, n_hypotheses=80, max_errors=3)

    cohort_certifiability = [
        {"cohort": "DevMath-711 (3-way Cal)", "n_cal": 250, "theoretically_certifiable_e0": 250 >= min_answered[0]},
        {"cohort": "DevMath-711 (50/50 Cal)", "n_cal": 355, "theoretically_certifiable_e0": 355 >= min_answered[0]},
        {"cohort": "Math_Omni_Disjoint (250/250)", "n_cal": 250, "theoretically_certifiable_e0": 250 >= min_answered[0]},
        {"cohort": "Pilot-300 (50/50)", "n_cal": 150, "theoretically_certifiable_e0": 150 >= min_answered[0]},
        {"cohort": "K32_Extension (50/50)", "n_cal": 30, "theoretically_certifiable_e0": 30 >= min_answered[0], "note": "n_cal=30 < 50 -> 0 errors still exceeds alpha=15% Clopper-Pearson UCB at M=320; evaluate at fixed operating point only"},
    ]

    # 2. Strict 20-fold 3-way GID-disjoint partition audit & raw fold records
    fold_audits: list[dict[str, Any]] = []
    fold_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f_i in range(N_FOLDS):
        ref_i, cal_i, ev_i = make_three_way_group_split(gids, seed=202600 + f_i)
        g_ref = {gids[j] for j in ref_i}
        g_cal = {gids[j] for j in cal_i}
        g_ev = {gids[j] for j in ev_i}
        ov_rc = len(g_ref & g_cal)
        ov_re = len(g_ref & g_ev)
        ov_ce = len(g_cal & g_ev)
        if ov_rc != 0 or ov_re != 0 or ov_ce != 0:
            raise AssertionError(f"Fold {f_i} GID overlap detected: {ov_rc}, {ov_re}, {ov_ce}")
        fold_splits.append((ref_i, cal_i, ev_i))
        fold_audits.append({
            "fold": f_i,
            "n_ref": len(ref_i),
            "n_cal": len(cal_i),
            "n_eval": len(ev_i),
            "gid_overlap_ref_cal": ov_rc,
            "gid_overlap_ref_eval": ov_re,
            "gid_overlap_cal_eval": ov_ce,
        })

    per_fold_rows: list[dict[str, Any]] = []
    for f_i, (ref_i, cal_i, ev_i) in enumerate(fold_splits):
        n_ref, n_cal, n_eval = len(ref_i), len(cal_i), len(ev_i)
        k8_ref_m = float(np.mean(k8_vec[ref_i]))
        k8_cal_m = float(np.mean(k8_vec[cal_i]))
        k8_ev_m = float(np.mean(k8_vec[ev_i]))
        _ = k8_ref_m

        for a_idx, nm in enumerate(ARM_ORDER):
            arm = arms[nm]
            pred = fit_feasibility_predictor(
                arm["acc"][:, ref_i], arm["corr"][:, ref_i], arm["tok"][:, ref_i], k8_vec[ref_i], delta=LTT_DELTA
            )

            # Regime A: fixed 0.65xK8 cap
            pred_fx = predict_fixed_cap_three_way_eval(
                pred, n_cal=n_cal, n_eval=n_eval, alpha=ALPHA, n_hypotheses=N_HYP,
                budget_frac=BUDGET_FRAC, n_mc_latent=3000, seed=910000 + 100 * f_i + a_idx,
            )
            ev_fx = calibrate_ltt_arm_p0(
                arm["acc"][:, cal_i], arm["corr"][:, cal_i], arm["tok"][:, cal_i],
                arm["acc"][:, ev_i], arm["corr"][:, ev_i], arm["tok"][:, ev_i],
                (ALPHA,), n_hypotheses=N_HYP, delta=LTT_DELTA, budget_cap=BUDGET_FRAC * k8_cal_m, free_uncertified=True,
            )[ALPHA]
            fx_cal_ok = bool(ev_fx["certified"])
            fx_chosen = int(ev_fx["chosen_idx"])
            fx_cal_frac = float(np.mean(arm["tok"][fx_chosen, cal_i]) / max(1e-12, k8_cal_m)) if fx_cal_ok else None
            fx_ev_frac = float(ev_fx["mean_tok"]) / max(1e-12, k8_ev_m) if fx_cal_ok else None
            fx_ev_rsk = float(ev_fx["conditional_risk"]) if (fx_cal_ok and ev_fx["n_acc"] > 0 and ev_fx["conditional_risk"] is not None) else None
            fx_ev_joint = bool(
                fx_cal_ok
                and ev_fx["n_acc"] > 0
                and fx_ev_rsk is not None
                and fx_ev_rsk <= ALPHA + 1e-12
                and float(ev_fx["mean_tok"]) <= BUDGET_FRAC * k8_ev_m + 1e-6
            )
            per_fold_rows.append({
                "fold": f_i,
                "regime": "fixed_cap_0.65x",
                "arm": nm,
                "n_ref": n_ref,
                "n_cal": n_cal,
                "n_eval": n_eval,
                "gid_overlap_max": 0,
                "chosen_idx_obs": fx_chosen,
                "cal_feasible_obs": fx_cal_ok,
                "cal_frac_obs": round(fx_cal_frac, 5) if fx_cal_frac is not None else None,
                "eval_n_acc_obs": int(ev_fx["n_acc"]),
                "eval_risk_obs": round(fx_ev_rsk, 5) if fx_ev_rsk is not None else None,
                "eval_c100_obs": round(float(ev_fx["correct_per_100"]), 3),
                "eval_frac_obs": round(fx_ev_frac, 5) if fx_ev_frac is not None else None,
                "eval_mean_calls_obs": round(float(np.mean(arm["exit_k"][fx_chosen, ev_i])), 4) if fx_cal_ok else None,
                "eval_mean_tok_obs": round(float(ev_fx["mean_tok"]), 1) if fx_cal_ok else None,
                "eval_joint_ok_obs": fx_ev_joint,
                "pred_p_cal_feas": round(float(pred_fx["p_cal_feasible"]), 4),
                "pred_cal_frac_med": round(float(pred_fx["pred_cal_frac_median"]), 5) if pred_fx["pred_cal_frac_median"] is not None else None,
                "pred_cal_frac_ci90_lo": round(float(pred_fx["pred_cal_frac_ci90"][0]), 5) if pred_fx["pred_cal_frac_ci90"] is not None else None,
                "pred_cal_frac_ci90_hi": round(float(pred_fx["pred_cal_frac_ci90"][1]), 5) if pred_fx["pred_cal_frac_ci90"] is not None else None,
                "pred_p_eval_joint_ok": round(float(pred_fx["p_eval_joint_ok"]), 4),
            })

            # Regime B: B* at gamma=80
            pred_bs = predict_b_star_holdout_probability(
                pred, n_cal=n_cal, n_eval=n_eval, alpha=ALPHA, gamma=GAMMA,
                n_hypotheses=N_HYP, n_mc_latent=3000, seed=920000 + 100 * f_i + a_idx,
            )
            obs_bs = compute_min_feasible_budget_point(
                arm, k8_vec, cal_i, ev_i, alpha=ALPHA, gamma=GAMMA,
                budget_fracs=(None,), n_hypotheses=N_HYP, delta=LTT_DELTA,
            )["b_star"]
            bs_ok = bool(obs_bs["feasible"])
            bs_chosen = int(obs_bs["chosen_idx"])
            bs_ev_n_acc = int(np.sum(arm["acc"][bs_chosen, ev_i])) if bs_ok else 0
            per_fold_rows.append({
                "fold": f_i,
                "regime": "b_star_gamma80",
                "arm": nm,
                "n_ref": n_ref,
                "n_cal": n_cal,
                "n_eval": n_eval,
                "gid_overlap_max": 0,
                "chosen_idx_obs": bs_chosen,
                "cal_feasible_obs": bs_ok,
                "cal_frac_obs": round(float(obs_bs["cal_frac_k8"]), 5) if bs_ok else None,
                "eval_n_acc_obs": bs_ev_n_acc,
                "eval_risk_obs": round(float(obs_bs["eval_risk"]), 5) if obs_bs["eval_risk"] is not None else None,
                "eval_c100_obs": round(float(obs_bs["eval_c100"]), 3),
                "eval_frac_obs": round(float(obs_bs["eval_frac_k8"]), 5) if bs_ok else None,
                "eval_mean_calls_obs": round(float(np.mean(arm["exit_k"][bs_chosen, ev_i])), 4) if bs_ok else None,
                "eval_mean_tok_obs": round(float(obs_bs["eval_mean_cost"]), 1) if bs_ok else None,
                "eval_joint_ok_obs": bool(obs_bs["eval_joint_ok"]),
                "pred_p_cal_feas": round(float(pred_bs["p_cal_b_star_feasible"]), 4),
                "pred_cal_frac_med": round(float(pred_bs["pred_cal_frac_median"]), 5) if pred_bs["pred_cal_frac_median"] is not None else None,
                "pred_cal_frac_ci90_lo": round(float(pred_bs["pred_cal_frac_ci90"][0]), 5) if pred_bs["pred_cal_frac_ci90"] is not None else None,
                "pred_cal_frac_ci90_hi": round(float(pred_bs["pred_cal_frac_ci90"][1]), 5) if pred_bs["pred_cal_frac_ci90"] is not None else None,
                "pred_p_eval_joint_ok": round(float(pred_bs["p_eval_joint_ok"]), 4),
            })

    # Export raw per-fold CSV
    csv_path = OUT_DIR / "batch1_three_way_per_fold.csv"
    fieldnames = list(per_fold_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in per_fold_rows:
            writer.writerow({k: ("NA" if v is None else v) for k, v in r.items()})

    # Aggregate summaries per regime & arm
    arm_summaries: dict[str, dict[str, Any]] = {}
    for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
        reg_tbl: dict[str, Any] = {}
        for nm in ARM_ORDER:
            sub = [r for r in per_fold_rows if r["regime"] == reg and r["arm"] == nm]
            both_frac = [r for r in sub if r["cal_frac_obs"] is not None and r["pred_cal_frac_med"] is not None]
            in_ci90 = [
                r["pred_cal_frac_ci90_lo"] <= r["cal_frac_obs"] <= r["pred_cal_frac_ci90_hi"]
                for r in both_frac
                if r["pred_cal_frac_ci90_lo"] is not None and r["pred_cal_frac_ci90_hi"] is not None
            ]
            reg_tbl[nm] = {
                "n_folds": len(sub),
                "obs_cal_feas_count": sum(1 for r in sub if r["cal_feasible_obs"]),
                "obs_cal_feas_rate": round(float(np.mean([r["cal_feasible_obs"] for r in sub])), 4),
                "pred_cal_feas_mean": round(float(np.mean([r["pred_p_cal_feas"] for r in sub])), 4),
                "cal_feas_brier": _brier([r["pred_p_cal_feas"] for r in sub], [r["cal_feasible_obs"] for r in sub]),
                "obs_eval_joint_ok_count": sum(1 for r in sub if r["eval_joint_ok_obs"]),
                "obs_eval_joint_ok_rate": round(float(np.mean([r["eval_joint_ok_obs"] for r in sub])), 4),
                "pred_eval_joint_ok_mean": round(float(np.mean([r["pred_p_eval_joint_ok"] for r in sub])), 4),
                "eval_joint_brier": _brier([r["pred_p_eval_joint_ok"] for r in sub], [r["eval_joint_ok_obs"] for r in sub]),
                "obs_cal_frac_median": round(float(np.median([r["cal_frac_obs"] for r in sub if r["cal_frac_obs"] is not None])), 4)
                if any(r["cal_frac_obs"] is not None for r in sub)
                else None,
                "pred_cal_frac_median_of_medians": round(float(np.median([r["pred_cal_frac_med"] for r in sub if r["pred_cal_frac_med"] is not None])), 4)
                if any(r["pred_cal_frac_med"] is not None for r in sub)
                else None,
                "cal_frac_mae_on_both_feasible": _mae([r["pred_cal_frac_med"] for r in both_frac], [r["cal_frac_obs"] for r in both_frac]),
                "cal_frac_ci90_coverage": round(float(np.mean(in_ci90)), 4) if in_ci90 else None,
                "n_both_frac_comparable": len(both_frac),
            }
        arm_summaries[reg] = reg_tbl

    # Paired Base -> Odd lossless deltas on identical folds
    by_key = {(r["fold"], r["regime"], r["arm"]): r for r in per_fold_rows}
    paired_deltas: dict[str, list[dict[str, Any]]] = {}
    for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
        reg_d: list[dict[str, Any]] = []
        for base_nm, odd_nm in LOSSLESS_PAIRS:
            df_obs, df_pred, d_tok, d_calls = [], [], [], []
            gain_feas = 0
            for f_i in range(N_FOLDS):
                rb = by_key[(f_i, reg, base_nm)]
                ro = by_key[(f_i, reg, odd_nm)]
                if ro["cal_feasible_obs"] and (not rb["cal_feasible_obs"]):
                    gain_feas += 1
                if rb["cal_frac_obs"] is not None and ro["cal_frac_obs"] is not None:
                    df_obs.append(float(ro["cal_frac_obs"]) - float(rb["cal_frac_obs"]))
                if rb["pred_cal_frac_med"] is not None and ro["pred_cal_frac_med"] is not None:
                    df_pred.append(float(ro["pred_cal_frac_med"]) - float(rb["pred_cal_frac_med"]))
                if rb["eval_mean_tok_obs"] is not None and ro["eval_mean_tok_obs"] is not None:
                    d_tok.append(float(rb["eval_mean_tok_obs"]) - float(ro["eval_mean_tok_obs"]))
                    d_calls.append(float(rb["eval_mean_calls_obs"]) - float(ro["eval_mean_calls_obs"]))
            reg_d.append({
                "pair": f"{base_nm}->{odd_nm}",
                "n_paired_folds": N_FOLDS,
                "odd_rescued_infeasible_folds": gain_feas,
                "n_both_cal_feasible": len(df_obs),
                "obs_delta_budget_frac_mean": round(float(np.mean(df_obs)), 5) if df_obs else None,
                "pred_delta_budget_frac_mean": round(float(np.mean(df_pred)), 5) if df_pred else None,
                "obs_eval_tok_saved_when_both_feasible": round(float(np.mean(d_tok)), 1) if d_tok else None,
                "obs_eval_calls_saved_when_both_feasible": round(float(np.mean(d_calls)), 4) if d_calls else None,
            })
        paired_deltas[reg] = reg_d

    payload = {
        "schema_version": "wp19_batch1_reconcile_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "feasibility_model.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "stopping_theory.py",
            ],
            config={"alpha": ALPHA, "gamma": GAMMA, "budget_frac": BUDGET_FRAC, "n_hypotheses": N_HYP, "n_folds": N_FOLDS},
            seeds={"three_way_seeds": list(range(202600, 202600 + N_FOLDS))},
        ),
        "analytical_min_answered_floor": {
            "m320_alpha15_delta10": min_answered,
            "m80_alpha15_delta10": min_answered_m80,
            "cohort_certifiability": cohort_certifiability,
        },
        "three_way_gid_disjoint_audit": fold_audits,
        "summary_by_regime_arm": arm_summaries,
        "paired_lossless_deltas": paired_deltas,
        "raw_csv_path": str(csv_path.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    _write_json(OUT_DIR / "batch1_reconcile.json", payload)

    lines = [
        "# WP19 第一批：严格三分区 (`Ref / Cal / Eval`) 重建与最小已答门槛核对",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "- **零泄漏分区核查**：20 折均将 DevMath-711 按 `question_group_id` 严格互斥切分为约 `211 / 250 / 250` 题（`Ref / Cal / Eval` 三组间最大 GID 交集 = **0**），仅使用冻结无训练臂（无跨折 OOF 张量泄漏）；每折仅从 `Ref` 拟合预测器、在 `Cal` 锁定单点、并在 `Eval` 独立验收。",
        f"- **理论最小已答认证门槛（`alpha=15%, delta=0.10`）**：`M=320` 允许 `0/1/2/3` 错需至少 `{min_answered}` 已答（`M=80` 需 `{min_answered_m80}`）；`K32_Extension` 的 30 题 `Cal`（`< 50`）按当前协议**理论上不可认证**，仅保留固定工作点等价性检验。",
        "",
        "## 一、固定 `0.65×K8` 预算帽严格三分区逐折汇总（`M=320`, 20 折）",
        "",
        "| 策略臂 | 实测 `Cal` 可行 | 预测 `Cal` 可行均值 (`Brier`) | 实测 `Eval` 全通过 | 预测 `Eval` 均值 (`Brier`) | 实测 vs 预测预算占比 (`MAE / 90%覆盖`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for nm in ARM_ORDER:
        r = arm_summaries["fixed_cap_0.65x"][nm]
        ocf = f"{r['obs_cal_frac_median']:.3f}×" if r["obs_cal_frac_median"] is not None else "NA"
        pcf = f"{r['pred_cal_frac_median_of_medians']:.3f}×" if r["pred_cal_frac_median_of_medians"] is not None else "NA"
        cov = f"{100*r['cal_frac_ci90_coverage']:.0f}%" if r["cal_frac_ci90_coverage"] is not None else "NA"
        mae = f"{r['cal_frac_mae_on_both_feasible']:.4f}" if r["cal_frac_mae_on_both_feasible"] is not None else "NA"
        lines.append(
            f"| `{nm}` | {r['obs_cal_feas_count']}/20 ({100*r['obs_cal_feas_rate']:.0f}%) | "
            f"{100*r['pred_cal_feas_mean']:.1f}% (`{r['cal_feas_brier']}`) | "
            f"{r['obs_eval_joint_ok_count']}/20 ({100*r['obs_eval_joint_ok_rate']:.0f}%) | "
            f"{100*r['pred_eval_joint_ok_mean']:.1f}% (`{r['eval_joint_brier']}`) | "
            f"{ocf} vs {pcf} (`{mae} / {cov}`) |"
        )

    lines.extend([
        "",
        "## 二、`B*`（`gamma=80, M=320`）最低可行预算严格三分区汇总（20 折）",
        "",
        "| 策略臂 | 实测 `Cal B*` 可行 | 预测 `Cal B*` (`Brier`) | 实测 `Eval` 联合达标 | 预测 `Eval` (`Brier`) | 实测 vs 预测中位 `B*` (`MAE / 90%覆盖`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for nm in ARM_ORDER:
        r = arm_summaries["b_star_gamma80"][nm]
        ocf = f"{r['obs_cal_frac_median']:.3f}×" if r["obs_cal_frac_median"] is not None else "NA"
        pcf = f"{r['pred_cal_frac_median_of_medians']:.3f}×" if r["pred_cal_frac_median_of_medians"] is not None else "NA"
        cov = f"{100*r['cal_frac_ci90_coverage']:.0f}%" if r["cal_frac_ci90_coverage"] is not None else "NA"
        mae = f"{r['cal_frac_mae_on_both_feasible']:.4f}" if r["cal_frac_mae_on_both_feasible"] is not None else "NA"
        lines.append(
            f"| `{nm}` | {r['obs_cal_feas_count']}/20 ({100*r['obs_cal_feas_rate']:.0f}%) | "
            f"{100*r['pred_cal_feas_mean']:.1f}% (`{r['cal_feas_brier']}`) | "
            f"{r['obs_eval_joint_ok_count']}/20 ({100*r['obs_eval_joint_ok_rate']:.0f}%) | "
            f"{100*r['pred_eval_joint_ok_mean']:.1f}% (`{r['eval_joint_brier']}`) | "
            f"{ocf} vs {pcf} (`{mae} / {cov}`) |"
        )

    lines.extend([
        "",
        "## 三、同三分区配对无损前后预算差与节省量（`Parent -> Odd`）",
        "",
        "| 口径 / 配对 | 共同可行折数 | 挽救不可行折 | 实测 `Δ预算占比` | 预测 `Δ预算占比` | 实测省 Token | 实测省调用 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for reg in ("fixed_cap_0.65x", "b_star_gamma80"):
        for d in paired_deltas[reg]:
            od = f"{d['obs_delta_budget_frac_mean']:+.4f}" if d["obs_delta_budget_frac_mean"] is not None else "NA"
            pd = f"{d['pred_delta_budget_frac_mean']:+.4f}" if d["pred_delta_budget_frac_mean"] is not None else "NA"
            dtok = f"{d['obs_eval_tok_saved_when_both_feasible']:+.1f}" if d["obs_eval_tok_saved_when_both_feasible"] is not None else "NA"
            dcal = f"{d['obs_eval_calls_saved_when_both_feasible']:+.4f}" if d["obs_eval_calls_saved_when_both_feasible"] is not None else "NA"
            lines.append(
                f"| `{reg} :: {d['pair']}` | {d['n_both_cal_feasible']}/20 | {d['odd_rescued_infeasible_folds']} | {od} | {pd} | {dtok} | {dcal} |"
            )

    (OUT_DIR / "BATCH1_RECONCILE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Batch 1 Reconcile completed in {payload['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
