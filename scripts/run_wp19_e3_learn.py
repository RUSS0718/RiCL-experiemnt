"""WP19 E3: Strictly Metadata-Free PACT-Learn vs PACT-Free Under 4-Way GID Isolation.

Evaluates Question-only (14 text features), Prefix-only (14 K4 features), and Joint (28 features)
with L2-regularized linear (primary) and L2-poly2 (nonlinear sensitivity) allocators across:
  - Strict 4-way GID-disjoint 20-split (Train / Tune / Cal / Eval, shared Cal & Eval) x 5 seeds
  - Strict 6-fold LOSO (Train / Tune / Cal inside 5 sources -> held-out source Eval) x 5 seeds
  - Strictly out-of-fold 5-fold frozen arms saved to ``e3_oof_frozen_arms.npz`` for E2/E4/E5/G3.

Outputs under ``results/pact_wp19/e3_learn_nofeatures/``:
  - ``e3_metadata_free_learn.json``
  - ``e3_oof_frozen_arms.npz``
  - ``E3_METADATA_FREE_LEARN_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gzip
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    apply_k4_reject_mask_lossless_on_s_odd8,
    build_fixed40_grid,
    calibrate_ltt_arm_p0,
    evaluate_odd_layer_certificate_for_s_p0,
    evaluate_policy_grid_p0,
    extract_difficulty_feature_matrix,
    extract_k4_feature_matrix,
    run_sc_crossfit_split,
)
from ricl_experiment.pact.stopping_theory import evaluate_lossless_odd_certificate_general_p0
from ricl_experiment.pact.wp19_learn import (
    QUESTION_TEXT_FEATURE_NAMES,
    build_strict_four_way_gid_split,
    build_strict_oof_k4_learn_arm,
    extract_question_text_feature_matrix,
    partition_positions_by_gid,
    run_strict_4way_k4_learn_split_multi_m,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import DEVMATH_COHORTS, load_devmath711_strict
from scripts.wp17_common import load_jsonl

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "e3_learn_nofeatures"
ALPHA = 0.15
BUDGET_FRAC = 0.65
EVAL_FRAC = 0.30
CAL_OF_NONEVAL = 0.56
SEEDS = (0, 1, 2, 3, 4)


def load_devmath711_question_texts(pool: Mapping[str, Any]) -> list[str]:
    """Load non-empty raw mathematical question strings for all 711 DevMath problems."""
    qmap: dict[tuple[str, str], str] = {}
    hard_bundle = REPO_ROOT / "results" / "wodag_v2_checkpoints" / "kaggle_train_dataset" / "stage2b_train_bundle.json.gz"
    with gzip.open(hard_bundle, "rt", encoding="utf-8") as fh:
        for pid, txt in json.load(fh)["p"].items():
            qmap[("Hard-201", str(pid))] = str(txt)
    fresh_bundle = REPO_ROOT / "results" / "wodag_v2_phase4" / "fresh2025_prm_inputs.json.gz"
    with gzip.open(fresh_bundle, "rt", encoding="utf-8") as fh:
        for pid, txt in json.load(fh)["p"].items():
            qmap[("fresh2025", str(pid))] = str(txt)

    src_jsonl = {
        "BlindDeepMath-100": REPO_ROOT / "results" / "pact_wp14_deepmath100" / "dataset" / "problems.jsonl",
        "Blind2026-90": REPO_ROOT / "results" / "pact_wp14_blind" / "blind2026_90_problems.jsonl",
        "P1_Blind120": REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "problems_260.jsonl",
        "B1_New140": REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_problems.jsonl",
    }
    for cname, path in src_jsonl.items():
        for row in load_jsonl(path):
            pid = str(row.get("problem_id") or row.get("id") or "")
            txt = str(row.get("problem") or row.get("question") or row.get("prompt") or "")
            if pid and txt.strip():
                qmap[(cname, pid)] = txt

    out = []
    missing = []
    for src, pid in zip(pool["srcs"], pool["pids"], strict=True):
        key = (str(src), str(pid))
        txt = qmap.get(key, "")
        if not txt.strip():
            missing.append(key)
        out.append(txt)
    if missing or len(out) != 711:
        raise AssertionError(f"DevMath question text recovery incomplete: n={len(out)}, missing={missing[:5]}")
    return out


def _eval_free_arm_strict_split(
    arm: Mapping[str, Any],
    full_k8_tok: np.ndarray,
    cal_pos: np.ndarray,
    eval_pos: np.ndarray,
    *,
    n_hypotheses: int,
) -> dict[str, Any]:
    b_cal = BUDGET_FRAC * float(np.mean(full_k8_tok[cal_pos]))
    res = calibrate_ltt_arm_p0(
        arm["acc"][:, cal_pos],
        arm["corr"][:, cal_pos],
        arm["tok"][:, cal_pos],
        arm["acc"][:, eval_pos],
        arm["corr"][:, eval_pos],
        arm["tok"][:, eval_pos],
        (ALPHA,),
        n_hypotheses=n_hypotheses,
        delta=LTT_DELTA,
        budget_cap=b_cal,
        free_uncertified=True,
    )[ALPHA]
    b_eval = BUDGET_FRAC * float(np.mean(full_k8_tok[eval_pos]))
    ev_tok = float(res["mean_tok"])
    feas = bool(res["certified"] and res["n_acc"] > 0 and ev_tok <= b_eval + 1e-6)
    risk = res["conditional_risk"]
    return {
        "feasible": feas,
        "status": "feasible" if feas else ("cal_infeasible" if not res["certified"] else "eval_over_budget"),
        "full_service_c100": float(res["correct_per_100"]) if feas else 0.0,
        "full_service_tok": ev_tok if res["certified"] else 0.0,
        "cond_c100": float(res["correct_per_100"]),
        "cond_risk_pct": (100.0 * float(risk)) if risk is not None else None,
        "mean_tok": ev_tok,
        "n_cal": len(cal_pos),
        "n_eval": len(eval_pos),
    }


def _summarize_runs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    feas = [r for r in rows if r["feasible"]]
    risks = [float(r["cond_risk_pct"]) for r in feas if r["cond_risk_pct"] is not None]
    seed_means_c100: list[float] = []
    seed_means_tok: list[float] = []
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        if "seed" in r:
            by_seed.setdefault(int(r["seed"]), []).append(r)
    for _sd, srows in sorted(by_seed.items()):
        seed_means_c100.append(float(np.mean([x["full_service_c100"] for x in srows])))
        seed_means_tok.append(float(np.mean([x["mean_tok"] for x in srows])))

    return {
        "n_runs": len(rows),
        "n_feasible": len(feas),
        "feas_rate": round(len(feas) / float(max(1, len(rows))), 4),
        "full_service_mean_c100": round(float(np.mean([r["full_service_c100"] for r in rows])), 4),
        "full_service_mean_tok": round(float(np.mean([r["full_service_tok"] for r in rows])), 1),
        "cond_feasible_mean_c100": round(float(np.mean([r["cond_c100"] for r in feas])), 4) if feas else None,
        "cond_feasible_mean_risk_pct": round(float(np.mean(risks)), 4) if risks else None,
        "cond_feasible_mean_tok": round(float(np.mean([r["mean_tok"] for r in feas])), 1) if feas else None,
        "mean_tok_all_runs": round(float(np.mean([r["mean_tok"] for r in rows])), 1),
        "seed_c100_sd_pp": round(float(np.std(seed_means_c100)), 4) if len(seed_means_c100) > 1 else None,
        "seed_tok_sd": round(float(np.std(seed_means_tok)), 1) if len(seed_means_tok) > 1 else None,
        "mean_train_ms": round(float(np.mean([r["train_time_ms"] for r in rows])), 2) if "train_time_ms" in rows[0] else 0.0,
        "mean_infer_ms_per_problem": round(float(np.mean([r["infer_ms_per_problem"] for r in rows])), 5)
        if "infer_ms_per_problem" in rows[0]
        else 0.0,
    }


def _write_e3_md(payload: dict[str, Any]) -> None:
    lines = [
        "# WP19 E3：严格 4 路 GID 隔离下的无元数据 `PACT-Learn` 评估报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "- **严格 4 路划分**：外层 `Eval=30%`（约 213 题），非 Eval 内 `Cal=56%`（约 279 题）、`Learn=44%`（`Train~145 / Tune~74`），`question_group_id` 两两严格零交集，所有学习器及随机权重均**严禁读取 `Cal` 标签**。",
        f"- **元数据零泄漏特征**：`Question-only`（{len(QUESTION_TEXT_FEATURE_NAMES)} 维纯题面特征，无 `source`/`difficulty_tag`/`correct`）、`Prefix-only`（14 维 Causal K4 特征）、`Joint`（28 维），均在 27 个超参格点 (`3 l2 × 3 lam × 3 mu`) 下先正则线性、再做 L2-poly2 敏感性测试。",
        "",
        "## 一、严格 4 路 20-Split × 5 Seed 汇总 (`M=320` 与 `M=80`)",
        "",
        "| 策略臂 | 元数据 | `M=320` 可行率 | `M=320 Full C100` (seed SD) | `M=320 Tok` | `M=80` 可行率 | `M=80 Full C100` | `M=80 Tok` | 训练/单题推理 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    s320 = payload["strict_4way_20splits_m320"]
    s80 = payload["strict_4way_20splits_m80"]
    for name in s320:
        r3, r8 = s320[name], s80[name]
        meta_flag = "读难度元数据" if "DifficultyOnly" in name else "无元数据"
        sd_txt = f" (±{r3['seed_c100_sd_pp']:.2f})" if r3["seed_c100_sd_pp"] is not None else ""
        lines.append(
            f"| `{name}` | {meta_flag} | {r3['n_feasible']}/{r3['n_runs']} ({100*r3['feas_rate']:.1f}%) | "
            f"{r3['full_service_mean_c100']:.2f}{sd_txt} | {r3['mean_tok_all_runs']:.0f} | "
            f"{r8['n_feasible']}/{r8['n_runs']} ({100*r8['feas_rate']:.1f}%) | "
            f"{r8['full_service_mean_c100']:.2f} | {r8['mean_tok_all_runs']:.0f} | "
            f"{r3['mean_train_ms']:.1f} / {r3['mean_infer_ms_per_problem']:.3f} |"
        )

    lines.extend([
        "",
        "## 二、6-Fold LOSO 跨源外推与晋级规则判定",
        "",
        "| 策略臂 | `LOSO M=320` 可行率 | `LOSO M=320 Full C100` | `LOSO M=320 Tok` | `LOSO M=80` 可行率 | `LOSO M=80 Full C100` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    l320 = payload["loso_strict_4way_m320"]
    l80 = payload["loso_strict_4way_m80"]
    for name in l320:
        r3, r8 = l320[name], l80[name]
        lines.append(
            f"| `{name}` | {r3['n_feasible']}/{r3['n_runs']} ({100*r3['feas_rate']:.1f}%) | "
            f"{r3['full_service_mean_c100']:.2f} | {r3['mean_tok_all_runs']:.0f} | "
            f"{r8['n_feasible']}/{r8['n_runs']} ({100*r8['feas_rate']:.1f}%) | {r8['full_service_mean_c100']:.2f} |"
        )

    lines.extend([
        "",
        "## 三、非线性敏感性 (`L2-poly2`) 与 Issue #87 §4 晋级结论",
        "",
        f"- **Issue #87 晋级裁决**：`{payload['promotion_decision']['decision']}`（详情见 JSON 逐项检验：`loso_feas_nondec`, `pooled_c100_nondec`, `full_cost_strictly_lower`）。",
        "",
    ])
    if payload["poly2_sensitivity_m320"]:
        lines.append("| Poly2 敏感性臂 | 划分范围 | `M=320` 可行率 | `M=320 Full C100` | `M=320 Tok` | 对比同划分 Linear (`C100 / Tok`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for k, v in payload["poly2_sensitivity_m320"].items():
            p = v["poly2"]
            l_ref = v["matched_linear"]
            lines.append(
                f"| `{k}` | {v['scope']} | {p['n_feasible']}/{p['n_runs']} | {p['full_service_mean_c100']:.2f} | {p['mean_tok_all_runs']:.0f} | "
                f"{l_ref['full_service_mean_c100']:.2f} / {l_ref['mean_tok_all_runs']:.0f} |"
            )

    (OUT_DIR / "E3_METADATA_FREE_LEARN_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool = load_devmath711_strict(wmap_key="p_adapt")
    qtexts = load_devmath711_question_texts(pool)
    paths = pool["paths"]
    scores = pool["scores"]
    gids = pool["gids"]
    srcs = pool["srcs"]
    pids = pool["pids"]
    refs = pool["refs"]
    n_prob = len(paths)

    x_q = extract_question_text_feature_matrix(qtexts)
    x_prefix = extract_k4_feature_matrix(paths, scores)
    x_joint = np.hstack([x_q, x_prefix])
    x_diff = extract_difficulty_feature_matrix(paths)

    taus = build_fixed40_grid(8, 1.0)
    common_kw = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}
    base_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus, "S", het_tier1_agree=True, **common_kw)
    s_odd8 = evaluate_odd_layer_certificate_for_s_p0(paths, scores, taus, horizon=8, base_s_arm=base_s, **common_kw)
    k2_ex8 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus, "K2_then_Exact_Stop", het_tier1_agree=True, **common_kw)
    k2_ex8_odd = evaluate_lossless_odd_certificate_general_p0(
        paths,
        scores,
        taus,
        parent_policy_name="K2_then_Exact_Stop",
        horizon=8,
        even_checkpoints=(2, 4, 6, 8),
        odd_checkpoints=(3, 5, 7),
        base_parent_arm=k2_ex8,
        arm_label="K2_then_Exact8_Odd",
        **common_kw,
    )

    st4_tok = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:4]) for seq in paths], dtype=np.float64)
    full_k8_tok = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    all_idx = np.arange(n_prob, dtype=np.int64)

    lin_specs = [
        ("S_Odd8_Q_lin", s_odd8, x_q),
        ("S_Odd8_Prefix_lin", s_odd8, x_prefix),
        ("S_Odd8_Joint_lin", s_odd8, x_joint),
        ("K2_Exact8_Odd_Q_lin", k2_ex8_odd, x_q),
        ("K2_Exact8_Odd_Joint_lin", k2_ex8_odd, x_joint),
    ]

    strict_rows: dict[tuple[int, str], list[dict[str, Any]]] = {(m, nm): [] for m in (80, 320) for nm in ["PACT_Free_S_Odd8", "K2_then_Exact8_Odd", *(x[0] for x in lin_specs), "B2_DifficultyOnly_Odd8_extraMeta"]}
    for sp_i in range(20):
        non_ev, ev = partition_positions_by_gid(gids, all_idx, first_frac=1.0 - EVAL_FRAC, seed=sp_i, salt="wp19_outer_eval")
        sp_base = build_strict_four_way_gid_split(gids, non_ev, ev, seed=sp_i, cal_frac_of_non_eval=CAL_OF_NONEVAL, learn_seed_offset=0)
        ci, ei = sp_base["cal_pos"], sp_base["eval_pos"]

        for m_hyp in (80, 320):
            strict_rows[(m_hyp, "PACT_Free_S_Odd8")].append(_eval_free_arm_strict_split(s_odd8, full_k8_tok, ci, ei, n_hypotheses=m_hyp))
            strict_rows[(m_hyp, "K2_then_Exact8_Odd")].append(_eval_free_arm_strict_split(k2_ex8_odd, full_k8_tok, ci, ei, n_hypotheses=m_hyp))
            # Extra-metadata reference (5-fold inner crossfit matching Layer 3/4 reference design, strictly tagged!)
            b2_fit = run_sc_crossfit_split(x_diff, gids, base_s, st4_tok, full_k8_tok, ci, ei, alpha=ALPHA, budget_frac=BUDGET_FRAC, n_hypotheses=m_hyp, compute_controls=False, seed=2026300 + sp_i, policy_name="B2_Diff_tmp")
            b2_arm = apply_k4_reject_mask_lossless_on_s_odd8(base_s, s_odd8, st4_tok, b2_fit["k4_reject_mask"], policy_name="B2_DifficultyOnly_Odd8_lossless")
            r_b2 = _eval_free_arm_strict_split(b2_arm, full_k8_tok, ci, ei, n_hypotheses=m_hyp)
            r_b2["train_time_ms"] = b2_fit["train_time_ms"]
            r_b2["infer_ms_per_problem"] = round(float(b2_fit["infer_time_ms"]) / float(max(1, len(ei))), 5)
            strict_rows[(m_hyp, "B2_DifficultyOnly_Odd8_extraMeta")].append(r_b2)

        for l_seed in SEEDS:
            sp = build_strict_four_way_gid_split(gids, non_ev, ev, seed=sp_i, cal_frac_of_non_eval=CAL_OF_NONEVAL, learn_seed_offset=l_seed)
            for arm_nm, base_arm, x_mat in lin_specs:
                res_m = run_strict_4way_k4_learn_split_multi_m(
                    x_mat, gids, base_arm, st4_tok, full_k8_tok, sp["train_pos"], sp["tune_pos"], sp["cal_pos"], sp["eval_pos"],
                    alpha=ALPHA, budget_frac=BUDGET_FRAC, m_list=(80, 320), basis="linear", policy_name=arm_nm
                )
                for m_hyp in (80, 320):
                    row = dict(res_m[m_hyp])
                    row["seed"] = l_seed
                    strict_rows[(m_hyp, arm_nm)].append(row)

    # 6-fold LOSO strict 4-way
    loso_rows: dict[tuple[int, str], list[dict[str, Any]]] = {(m, nm): [] for m in (80, 320) for nm in ["PACT_Free_S_Odd8", "K2_then_Exact8_Odd", *(x[0] for x in lin_specs), "B2_DifficultyOnly_Odd8_extraMeta"]}
    for f_i, holdout in enumerate(DEVMATH_COHORTS):
        ei = np.asarray([i for i, s in enumerate(srcs) if s == holdout], dtype=np.int64)
        non_ev = np.asarray([i for i, s in enumerate(srcs) if s != holdout], dtype=np.int64)
        sp_base = build_strict_four_way_gid_split(gids, non_ev, ei, seed=900 + f_i, cal_frac_of_non_eval=CAL_OF_NONEVAL, learn_seed_offset=0)
        ci = sp_base["cal_pos"]
        for m_hyp in (80, 320):
            r_f = _eval_free_arm_strict_split(s_odd8, full_k8_tok, ci, ei, n_hypotheses=m_hyp)
            r_f["holdout"] = holdout
            loso_rows[(m_hyp, "PACT_Free_S_Odd8")].append(r_f)
            r_k2 = _eval_free_arm_strict_split(k2_ex8_odd, full_k8_tok, ci, ei, n_hypotheses=m_hyp)
            r_k2["holdout"] = holdout
            loso_rows[(m_hyp, "K2_then_Exact8_Odd")].append(r_k2)
            b2_fit = run_sc_crossfit_split(x_diff, gids, base_s, st4_tok, full_k8_tok, ci, ei, alpha=ALPHA, budget_frac=BUDGET_FRAC, n_hypotheses=m_hyp, compute_controls=False, seed=2026700 + f_i)
            b2_arm = apply_k4_reject_mask_lossless_on_s_odd8(base_s, s_odd8, st4_tok, b2_fit["k4_reject_mask"])
            r_b2 = _eval_free_arm_strict_split(b2_arm, full_k8_tok, ci, ei, n_hypotheses=m_hyp)
            r_b2["holdout"] = holdout
            r_b2["train_time_ms"] = b2_fit["train_time_ms"]
            r_b2["infer_ms_per_problem"] = round(float(b2_fit["infer_time_ms"]) / float(max(1, len(ei))), 5)
            loso_rows[(m_hyp, "B2_DifficultyOnly_Odd8_extraMeta")].append(r_b2)

        for l_seed in SEEDS:
            sp = build_strict_four_way_gid_split(gids, non_ev, ei, seed=900 + f_i, cal_frac_of_non_eval=CAL_OF_NONEVAL, learn_seed_offset=l_seed)
            for arm_nm, base_arm, x_mat in lin_specs:
                res_m = run_strict_4way_k4_learn_split_multi_m(
                    x_mat, gids, base_arm, st4_tok, full_k8_tok, sp["train_pos"], sp["tune_pos"], sp["cal_pos"], sp["eval_pos"],
                    alpha=ALPHA, budget_frac=BUDGET_FRAC, m_list=(80, 320), basis="linear", policy_name=arm_nm
                )
                for m_hyp in (80, 320):
                    row = dict(res_m[m_hyp])
                    row["seed"] = l_seed
                    row["holdout"] = holdout
                    loso_rows[(m_hyp, arm_nm)].append(row)

    # Nonlinear sensitivity (L2-poly2 with identical 27-config grid, l2_grid=(10, 50, 200))
    poly2_specs = [
        ("S_Odd8_Q_poly2", "S_Odd8_Q_lin", s_odd8, x_q, "3_splits_plus_6_loso", (0, 1, 2), True),
        ("S_Odd8_Prefix_poly2", "S_Odd8_Prefix_lin", s_odd8, x_prefix, "3_splits_plus_6_loso", (0, 1, 2), True),
        ("S_Odd8_Joint_poly2", "S_Odd8_Joint_lin", s_odd8, x_joint, "3_splits_seed0", (0, 1, 2), False),
    ]
    poly2_m320: dict[str, Any] = {}
    for p_nm, lin_nm, base_arm, x_mat, scope, sp_ids, do_loso in poly2_specs:
        p_rows, l_rows = [], []
        for sp_i in sp_ids:
            non_ev, ev = partition_positions_by_gid(gids, all_idx, first_frac=1.0 - EVAL_FRAC, seed=sp_i, salt="wp19_outer_eval")
            sp = build_strict_four_way_gid_split(gids, non_ev, ev, seed=sp_i, cal_frac_of_non_eval=CAL_OF_NONEVAL, learn_seed_offset=0)
            rp = run_strict_4way_k4_learn_split_multi_m(x_mat, gids, base_arm, st4_tok, full_k8_tok, sp["train_pos"], sp["tune_pos"], sp["cal_pos"], sp["eval_pos"], alpha=ALPHA, budget_frac=BUDGET_FRAC, m_list=(80, 320), l2_grid=(10.0, 50.0, 200.0), basis="poly2", policy_name=p_nm)
            rl = run_strict_4way_k4_learn_split_multi_m(x_mat, gids, base_arm, st4_tok, full_k8_tok, sp["train_pos"], sp["tune_pos"], sp["cal_pos"], sp["eval_pos"], alpha=ALPHA, budget_frac=BUDGET_FRAC, m_list=(80, 320), basis="linear", policy_name=lin_nm)
            p_rows.append(rp[320])
            l_rows.append(rl[320])
        if do_loso:
            for f_i, holdout in enumerate(DEVMATH_COHORTS):
                ei = np.asarray([i for i, s in enumerate(srcs) if s == holdout], dtype=np.int64)
                non_ev = np.asarray([i for i, s in enumerate(srcs) if s != holdout], dtype=np.int64)
                sp = build_strict_four_way_gid_split(gids, non_ev, ei, seed=900 + f_i, cal_frac_of_non_eval=CAL_OF_NONEVAL, learn_seed_offset=0)
                rp = run_strict_4way_k4_learn_split_multi_m(x_mat, gids, base_arm, st4_tok, full_k8_tok, sp["train_pos"], sp["tune_pos"], sp["cal_pos"], sp["eval_pos"], alpha=ALPHA, budget_frac=BUDGET_FRAC, m_list=(80, 320), l2_grid=(10.0, 50.0, 200.0), basis="poly2", policy_name=p_nm)
                rl = run_strict_4way_k4_learn_split_multi_m(x_mat, gids, base_arm, st4_tok, full_k8_tok, sp["train_pos"], sp["tune_pos"], sp["cal_pos"], sp["eval_pos"], alpha=ALPHA, budget_frac=BUDGET_FRAC, m_list=(80, 320), basis="linear", policy_name=lin_nm)
                p_rows.append(rp[320])
                l_rows.append(rl[320])
        poly2_m320[p_nm] = {"scope": scope, "poly2": _summarize_runs(p_rows), "matched_linear": _summarize_runs(l_rows)}

    # Build 5-fold outer OOF frozen tensors (strictly Train+Tune only) + multi-seed audit
    oof_save: dict[str, np.ndarray] = {}
    oof_meta: dict[str, Any] = {}
    for arm_nm, base_arm, x_mat in lin_specs[:3] + [lin_specs[4]]:
        seed_arms = [
            build_strict_oof_k4_learn_arm(
                x_mat, gids, base_arm, st4_tok, full_k8_tok, alpha=ALPHA, budget_frac=BUDGET_FRAC,
                n_hypotheses=320, n_outer_folds=5, basis="linear", seed=2026500 + 17 * sd, policy_name=f"{arm_nm}_OOF"
            )
            for sd in SEEDS
        ]
        a0 = seed_arms[0]
        oof_save[f"{arm_nm}__acc"] = a0["acc"]
        oof_save[f"{arm_nm}__corr"] = a0["corr"]
        oof_save[f"{arm_nm}__tok"] = a0["tok"]
        oof_save[f"{arm_nm}__exit_k"] = a0["exit_k"]
        oof_save[f"{arm_nm}__k4_reject_mask"] = a0["k4_reject_mask"]
        oof_meta[arm_nm] = {
            "seed0_oof_meta": a0["oof_meta"],
            "n_seeds": len(seed_arms),
        }
    np.savez_compressed(OUT_DIR / "e3_oof_frozen_arms.npz", **oof_save)

    sum_s80 = {nm: _summarize_runs(strict_rows[(80, nm)]) for nm in [x[1] for x in strict_rows if x[0] == 80]}
    sum_s320 = {nm: _summarize_runs(strict_rows[(320, nm)]) for nm in [x[1] for x in strict_rows if x[0] == 320]}
    sum_l80 = {nm: _summarize_runs(loso_rows[(80, nm)]) for nm in [x[1] for x in loso_rows if x[0] == 80]}
    sum_l320 = {nm: _summarize_runs(loso_rows[(320, nm)]) for nm in [x[1] for x in loso_rows if x[0] == 320]}

    # Exact Issue #87 §4 promotion rule evaluation for S_Odd8 learn candidates at M=320
    free_l320 = sum_l320["PACT_Free_S_Odd8"]
    free_s320 = sum_s320["PACT_Free_S_Odd8"]
    promo_checks = {}
    promoted = None
    for cand in ("S_Odd8_Q_lin", "S_Odd8_Prefix_lin", "S_Odd8_Joint_lin"):
        cl, cs = sum_l320[cand], sum_s320[cand]
        ok_loso_feas = cl["feas_rate"] >= free_l320["feas_rate"] - 1e-12
        ok_c100 = cs["full_service_mean_c100"] >= free_s320["full_service_mean_c100"] - 1e-12
        ok_cost = cs["mean_tok_all_runs"] < free_s320["mean_tok_all_runs"] - 1.0
        passes = bool(ok_loso_feas and ok_c100 and ok_cost)
        promo_checks[cand] = {
            "loso_feas_rate": cl["feas_rate"],
            "free_loso_feas_rate": free_l320["feas_rate"],
            "pooled_c100": cs["full_service_mean_c100"],
            "free_pooled_c100": free_s320["full_service_mean_c100"],
            "mean_tok": cs["mean_tok_all_runs"],
            "free_mean_tok": free_s320["mean_tok_all_runs"],
            "loso_feas_nondec": ok_loso_feas,
            "pooled_c100_nondec": ok_c100,
            "full_cost_strictly_lower": ok_cost,
            "passes_promotion_rule": passes,
        }
        if passes and (promoted is None or cs["full_service_mean_c100"] > sum_s320[promoted]["full_service_mean_c100"]):
            promoted = cand

    payload = {
        "schema_version": "wp19_e3_learn_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "split_protocol": {"eval_frac": EVAL_FRAC, "cal_frac_of_non_eval": CAL_OF_NONEVAL, "seeds": list(SEEDS), "zero_cal_leakage": True},
        "question_text_recovery": {"n_problems": len(qtexts), "n_features": len(QUESTION_TEXT_FEATURE_NAMES), "feature_names": list(QUESTION_TEXT_FEATURE_NAMES)},
        "strict_4way_20splits_m80": sum_s80,
        "strict_4way_20splits_m320": sum_s320,
        "loso_strict_4way_m80": sum_l80,
        "loso_strict_4way_m320": sum_l320,
        "poly2_sensitivity_m320": poly2_m320,
        "oof_frozen_meta": oof_meta,
        "promotion_decision": {
            "decision": f"PROMOTE_LEARN ({promoted})" if promoted else "KEEP_FREE (S_Odd8)",
            "locked_A_by_rule": promoted if promoted else "PACT_Free_S_Odd8",
            "candidate_checks_m320": promo_checks,
        },
    }
    _write_json(OUT_DIR / "e3_metadata_free_learn.json", payload)
    _write_e3_md(payload)
    print(f"E3 completed in {payload['elapsed_s']}s | Decision: {payload['promotion_decision']['decision']}")
    for k, v in sum_s320.items():
        print(f"  {k:34s} feas={v['n_feasible']}/{v['n_runs']} c100={v['full_service_mean_c100']:.2f} tok={v['mean_tok_all_runs']:.0f}")


if __name__ == "__main__":
    main()
