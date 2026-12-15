"""WP19 E2 & E4: Full Factorial Matrix, Execution-Granularity Fairness, and Complete Baseline Registry.

Strictly offline (0 API / 0 GPU), reading DevMath-711 p_adapt and E3 frozen OOF arms.
Outputs under ``results/pact_wp19/e2_e4_fairness/``:
  - ``e2_e4_fairness_and_matrix.json``
  - ``E2_E4_FAIRNESS_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import json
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
    audit_case_logprobs_availability,
    calibrate_conformal_thinking_split,
    calibrate_ltt_arm_p0,
    evaluate_conformal_thinking_p0,
    evaluate_f2r_native_p0,
    evaluate_f2r_p0,
    evaluate_next_sample_batch_alloc_p0,
    evaluate_next_sample_stream_p0,
    evaluate_policy_grid_p0,
    evaluate_random_k_independent_weights,
    evaluate_reas_native_k1_p0,
)
from ricl_experiment.pact.stopping_theory import evaluate_lossless_odd_certificate_general_p0
from ricl_experiment.pact.wp19_learn import (
    build_strict_four_way_gid_split,
    partition_positions_by_gid,
)
from scripts.build_wp18_round1_dataset import FROZEN_COST_RATES_USD
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_1_mainline_offline import (
    _assemble_k_tensors,
    _make_group_split_positions,
    _sample_random_ks_by_gid,
    _uniform_mixture_for_budget,
)
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import (
    DEVMATH_COHORTS,
    build_p0_arm_suite,
    load_devmath711_strict,
)
from scripts.wp17_common import load_all_diagnostic_cohorts

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "e2_e4_fairness"
E3_NPZ_PATH = REPO_ROOT / "results" / "pact_wp19" / "e3_learn_nofeatures" / "e3_oof_frozen_arms.npz"
ALPHA = 0.15
BUDGET_FRAC = 0.65


def _trace_proxy_usd_5cohort(trace: Mapping[str, Any]) -> float:
    """Compute partial API-rate USD sensitivity proxy using prompt/output split where recorded."""
    pt = trace.get("prompt_tokens")
    ot = trace.get("output_tokens")
    if pt is None or ot is None:
        return 0.0
    cohort = str(trace.get("cohort") or trace.get("model") or "").lower()
    if "glm" in cohort:
        mkey = "GLM-5.3-Flash"
    elif "minimax" in cohort:
        mkey = "MiniMax-M3.1-Flash"
    else:
        mkey = "DeepSeek-V4.1-Flash"
    r = FROZEN_COST_RATES_USD["models_per_1m_tokens"][mkey]
    return (float(pt) * float(r["input"]) + float(ot) * float(r["output"])) / 1_000_000.0


def _compute_arm_prefix_usd_matrix(
    arm: Mapping[str, Any],
    paths: Sequence[Sequence[Mapping[str, Any]]],
    has_split_mask: np.ndarray,
) -> np.ndarray:
    """Reconstruct exact 5-cohort partial USD tensor from ``arm['exit_k']`` (0 on Hard-201)."""
    ex = np.asarray(arm["exit_k"], dtype=np.int32)
    _n_tau, n_prob = ex.shape
    cum_usd = np.zeros((n_prob, 9), dtype=np.float64)
    for p_i, seq in enumerate(paths):
        if not has_split_mask[p_i]:
            continue
        acc_u = 0.0
        for k_i in range(1, min(9, len(seq) + 1)):
            acc_u += _trace_proxy_usd_5cohort(seq[k_i - 1])
            cum_usd[p_i, k_i] = acc_u
    p_idx = np.arange(n_prob, dtype=np.int64)[None, :]
    return cum_usd[p_idx, np.clip(ex, 0, 8)]


def _eval_ltt_table(
    arm: Mapping[str, Any],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    full_k8_tok: np.ndarray,
    *,
    n_hypotheses: int,
    has_split_mask: np.ndarray,
    usd_mat: np.ndarray | None = None,
    budget_frac: float | None = BUDGET_FRAC,
) -> dict[str, Any]:
    acc = np.asarray(arm["acc"], dtype=bool)
    corr = np.asarray(arm["corr"], dtype=bool)
    tok = np.asarray(arm["tok"], dtype=np.float64)
    ex = np.asarray(arm["exit_k"], dtype=np.int32) if "exit_k" in arm else None

    rows: list[dict[str, Any]] = []
    for tag, ci, ei in split_pairs:
        b_cal = (float(budget_frac) * float(np.mean(full_k8_tok[ci]))) if budget_frac is not None else None
        b_eval = (float(budget_frac) * float(np.mean(full_k8_tok[ei]))) if budget_frac is not None else None
        res = calibrate_ltt_arm_p0(
            acc[:, ci],
            corr[:, ci],
            tok[:, ci],
            acc[:, ei],
            corr[:, ei],
            tok[:, ei],
            (ALPHA,),
            n_hypotheses=n_hypotheses,
            delta=LTT_DELTA,
            budget_cap=b_cal,
            free_uncertified=True,
        )[ALPHA]
        ev_tok = float(res["mean_tok"])
        feas = bool(
            res["certified"]
            and res["n_acc"] > 0
            and (b_eval is None or ev_tok <= b_eval + 1e-6)
        )
        c_idx = int(res["chosen_idx"])
        ev_k = float(np.mean(ex[c_idx, ei])) if (ex is not None and c_idx >= 0) else 0.0
        sub5 = has_split_mask[ei]
        ev_usd5 = (
            float(np.mean(usd_mat[c_idx, ei][sub5]))
            if (usd_mat is not None and c_idx >= 0 and np.any(sub5))
            else None
        )
        rows.append(
            {
                "tag": tag,
                "feasible": feas,
                "chosen_idx": c_idx,
                "full_c100": float(res["correct_per_100"]) if feas else 0.0,
                "full_tok": ev_tok if res["certified"] else 0.0,
                "cond_c100": float(res["correct_per_100"]),
                "cond_w100": 100.0 * float(res["n_err"]) / float(max(1, len(ei))),
                "cond_cov_pct": 100.0 * float(res["coverage"]),
                "cond_risk_pct": (100.0 * float(res["conditional_risk"])) if res["conditional_risk"] is not None else None,
                "mean_tok": ev_tok,
                "mean_exit_k": ev_k,
                "mean_usd_5cohort": ev_usd5,
            }
        )

    feas_rows = [r for r in rows if r["feasible"]]
    risks = [float(r["cond_risk_pct"]) for r in feas_rows if r["cond_risk_pct"] is not None]
    usds = [float(r["mean_usd_5cohort"]) for r in feas_rows if r["mean_usd_5cohort"] is not None]
    return {
        "n_splits": len(rows),
        "n_feasible": len(feas_rows),
        "feas_rate": round(len(feas_rows) / float(max(1, len(rows))), 4),
        "full_service_c100": round(float(np.mean([r["full_c100"] for r in rows])), 4),
        "full_service_tok": round(float(np.mean([r["full_tok"] for r in rows])), 1),
        "cond_c100": round(float(np.mean([r["cond_c100"] for r in feas_rows])), 4) if feas_rows else None,
        "cond_w100": round(float(np.mean([r["cond_w100"] for r in feas_rows])), 4) if feas_rows else None,
        "cond_cov_pct": round(float(np.mean([r["cond_cov_pct"] for r in feas_rows])), 2) if feas_rows else None,
        "cond_risk_pct": round(float(np.mean(risks)), 3) if risks else None,
        "cond_tok": round(float(np.mean([r["mean_tok"] for r in feas_rows])), 1) if feas_rows else None,
        "cond_exit_k": round(float(np.mean([r["mean_exit_k"] for r in feas_rows])), 3) if feas_rows else None,
        "cond_usd_5cohort_per_1k": round(1000.0 * float(np.mean(usds)), 4) if usds else None,
        "per_split_meta": [
            {k: r[k] for k in ("tag", "feasible", "chosen_idx", "cond_c100", "mean_tok", "mean_exit_k")}
            for r in rows
        ],
    }


def _eval_fixed_tau_ref(
    arm: Mapping[str, Any],
    ref_idxs: Sequence[int | None],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    usd_mat: np.ndarray | None,
    has_split_mask: np.ndarray,
) -> dict[str, Any]:
    """Evaluate arm at fixed threshold indices locked by anchor policy ``S`` on each split."""
    acc = np.asarray(arm["acc"], dtype=bool)
    corr = np.asarray(arm["corr"], dtype=bool)
    tok = np.asarray(arm["tok"], dtype=np.float64)
    ex = np.asarray(arm["exit_k"], dtype=np.int32)
    c100s, w100s, covs, risks, toks, ks, usds = [], [], [], [], [], [], []
    for sp_i, (_tag, _ci, ei) in enumerate(split_pairs):
        idx = ref_idxs[sp_i]
        if idx is None or idx < 0:
            continue
        ea = acc[idx, ei]
        ey = ea & corr[idx, ei]
        ew = ea & (~corr[idx, ei])
        na = int(np.sum(ea))
        c100s.append(100.0 * float(np.sum(ey)) / float(len(ei)))
        w100s.append(100.0 * float(np.sum(ew)) / float(len(ei)))
        covs.append(100.0 * float(na) / float(len(ei)))
        if na > 0:
            risks.append(100.0 * float(np.sum(ew)) / float(na))
        toks.append(float(np.mean(tok[idx, ei])))
        ks.append(float(np.mean(ex[idx, ei])))
        sub5 = has_split_mask[ei]
        if usd_mat is not None and np.any(sub5):
            usds.append(float(np.mean(usd_mat[idx, ei][sub5])))
    return {
        "n_eval_splits": len(c100s),
        "c100": round(float(np.mean(c100s)), 4) if c100s else None,
        "w100": round(float(np.mean(w100s)), 4) if w100s else None,
        "cov_pct": round(float(np.mean(covs)), 2) if covs else None,
        "risk_pct": round(float(np.mean(risks)), 3) if risks else None,
        "mean_tok": round(float(np.mean(toks)), 1) if toks else None,
        "mean_exit_k": round(float(np.mean(ks)), 3) if ks else None,
        "mean_usd_5cohort_per_1k": round(1000.0 * float(np.mean(usds)), 4) if usds else None,
    }


def _eval_unfiltered_vec(
    vec_arm: Mapping[str, Any],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    acc = np.asarray(vec_arm["acc"], dtype=bool)
    corr = np.asarray(vec_arm["corr"], dtype=bool)
    tok = np.asarray(vec_arm["tok"], dtype=np.float64)
    ex = np.asarray(vec_arm["exit_k"], dtype=np.int32)
    c100s, w100s, covs, risks, toks, ks = [], [], [], [], [], []
    for _tag, _ci, ei in split_pairs:
        ea = acc[ei]
        ec = corr[ei]
        na = int(np.sum(ea))
        ny = int(np.sum(ea & ec))
        c100s.append(100.0 * ny / float(len(ei)))
        w100s.append(100.0 * (na - ny) / float(len(ei)))
        covs.append(100.0 * na / float(len(ei)))
        if na > 0:
            risks.append(100.0 * (na - ny) / float(na))
        toks.append(float(np.mean(tok[ei])))
        ks.append(float(np.mean(ex[ei])))
    return {
        "n_splits": len(split_pairs),
        "c100": round(float(np.mean(c100s)), 4),
        "w100": round(float(np.mean(w100s)), 4),
        "cov_pct": round(float(np.mean(covs)), 2),
        "risk_pct": round(float(np.mean(risks)), 3) if risks else None,
        "mean_tok": round(float(np.mean(toks)), 1),
        "mean_exit_k": round(float(np.mean(ks)), 3),
    }


def _write_e2_e4_md(payload: dict[str, Any]) -> None:
    lines = [
        "# WP19 E2 & E4：全因子消融矩阵、执行粒度公平性与完整基线注册表",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "- **重要口径说明**：`tokens`（`total_tokens`）覆盖全部 DevMath-711；5-队列代理美元（`/1k 题`）排除缺少输入/输出切分的 `Hard-201`（`n=201`），仅作 510 题部分费用敏感性，不作全池实费宣称。",
        "- **复用 #85 结论（未重跑）**：领先差/分母/K2/早答早拒消融直接复用 Layer 2；`S+C`、`DirectNetUtility`、`TruncOnly` 与 30 次打乱直接复用 Layer 3。",
        "",
        "## 一、E4 执行粒度公平性配对（同模型 / 同轨迹 / 同顺序 / 同信息 / 同 M=320 与 M=80）",
        "",
        "| 策略组 (`原版 -> 优化版`) | 50/50 M=80 原版 (`C100 / Tok`) | 优化版 (`C100 / Tok`) | 节流 `dTok` (%) | 50/50 M=320 原版 (`C100 / Tok`) | 优化版 (`C100 / Tok`) | 节流 `dTok` (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    g80 = payload["e4_granularity_pairs"]["legacy20_m80"]
    g320 = payload["e4_granularity_pairs"]["legacy20_m320"]
    for pname in g80:
        a, b = g80[pname], g320[pname]
        lines.append(
            f"| `{pname}` (`{a['orig_name']} -> {a['opt_name']}`) | "
            f"{a['orig_c100']:.2f} / {a['orig_tok']:.0f} | **{a['opt_c100']:.2f} / {a['opt_tok']:.0f}** | "
            f"{a['delta_tok']:+.0f} ({a['pct_tok_saved']:+.1f}%) | "
            f"{b['orig_c100']:.2f} / {b['orig_tok']:.0f} | **{b['opt_c100']:.2f} / {b['opt_tok']:.0f}** | "
            f"{b['delta_tok']:+.0f} ({b['pct_tok_saved']:+.1f}%) |"
        )

    lines.extend([
        "",
        "### PACT (`S_Odd8`) 相对同粒度强对照的独立贡献（`50/50` 划分）",
        "",
        f"- **vs `K2_then_Exact8` (`M=80`)**：原版节省 `{payload['e4_pact_net_contribution']['m80_vs_k2_orig_save_pct']:.2f}%`，开放 K3/5/7 后 **仅剩 `{payload['e4_pact_net_contribution']['m80_vs_k2_odd_save_pct']:.2f}%`**（执行粒度解释了 `{payload['e4_pact_net_contribution']['m80_granularity_explained_pct_of_gap']:.1f}%` 的表面计算优势！）。",
        f"- **vs `K6` (`M=80`)**：原版节省 `{payload['e4_pact_net_contribution']['m80_vs_k6_orig_save_pct']:.2f}%`，开放 K3/5 后仍节 `{payload['e4_pact_net_contribution']['m80_vs_k6_odd_save_pct']:.2f}%`。",
        f"- **vs `F2R3_LTT` (`M=80`)**：两条一批 (`batch=2`) 节省 `{payload['e4_pact_net_contribution']['m80_vs_f2r3_batch2_save_pct']:.2f}%`，逐条结算 (`batch=1`) 仍节 `{payload['e4_pact_net_contribution']['m80_vs_f2r3_pertrace_save_pct']:.2f}%`。",
        "",
        "## 二、E2 全因子表（`50/50 M=80` 独立校准 vs 固定 `t_S` 门槛）",
        "",
        "| 策略臂 | 母策略 | 元数据 | `M=80` 可行 | `C100` | `W100` | 覆盖率(%) | 风险(%) | Exit-K | Mean Tok | 5队列USD(/1k) | 固定 `t_S` (`C100 / Tok`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    t80 = payload["e2_full_matrix"]["legacy20_m80"]
    tfx = payload["e2_full_matrix"]["fixed_tau_at_S_legacy20_m80"]
    for nm, r in t80.items():
        par = payload["parent_mapping"].get(nm, nm)
        meta_lbl = "读难度元数据" if r.get("uses_dataset_metadata") else "无元数据"
        fx = tfx.get(nm)
        fx_str = f"{fx['c100']:.2f} / {fx['mean_tok']:.0f}" if (fx and fx["c100"] is not None) else "-"
        u_str = f"\\${r['cond_usd_5cohort_per_1k']:.3f}" if r["cond_usd_5cohort_per_1k"] is not None else "-"
        c_str = f"{r['cond_c100']:.2f}" if r["cond_c100"] is not None else "NA"
        w_str = f"{r['cond_w100']:.2f}" if r["cond_w100"] is not None else "NA"
        cov_str = f"{r['cond_cov_pct']:.1f}" if r["cond_cov_pct"] is not None else "NA"
        rsk_str = f"{r['cond_risk_pct']:.2f}" if r["cond_risk_pct"] is not None else "NA"
        k_str = f"{r['cond_exit_k']:.2f}" if r["cond_exit_k"] is not None else "NA"
        tok_str = f"{r['cond_tok']:.0f}" if r["cond_tok"] is not None else "0"
        lines.append(
            f"| `{nm}` | `{par}` | {meta_lbl} | {r['n_feasible']}/{r['n_splits']} | **{r['full_service_c100']:.2f}** (cond {c_str}) | "
            f"{w_str} | {cov_str} | {rsk_str} | {k_str} | {tok_str} | {u_str} | {fx_str} |"
        )

    lines.extend([
        "",
        "## 三、E4 外部基线完整资格分列表（Native vs Matched-M LTT & Random-K & CASE）",
        "",
        f"- **CASE 日志审计**：`has_logprobs={payload['case_logprobs_audit']['has_logprobs']}`（缺失字段：{payload['case_logprobs_audit']['missing_fields']}，仅记录不可运行与开源重现路径）。",
        "",
        "| 基线臂 | 口径分类 | `50/50 M=80` 可行 | `M=80 C100` | `M=80 Tok` | `50/50 M=320` 可行 | `M=320 C100` | `M=320 Tok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for nm, bdict in payload["e4_external_registry"].items():
        if bdict.get("type") == "unfiltered_native":
            r = bdict["legacy20"]
            lines.append(f"| `{nm}` | Native 未筛选 | 20/20 (无门槛) | {r['c100']:.2f} | {r['mean_tok']:.0f} | - | - | - |")
        else:
            r8, r3 = bdict["legacy20_m80"], bdict["legacy20_m320"]
            lines.append(
                f"| `{nm}` | {bdict['type']} | {r8['n_feasible']}/{r8['n_splits']} | {r8['full_service_c100']:.2f} | {r8['full_service_tok']:.0f} | "
                f"{r3['n_feasible']}/{r3['n_splits']} | {r3['full_service_c100']:.2f} | {r3['full_service_tok']:.0f} |"
            )

    (OUT_DIR / "E2_E4_FAIRNESS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not E3_NPZ_PATH.is_file():
        raise FileNotFoundError(f"Missing E3 OOF npz: {E3_NPZ_PATH}")

    pool = load_devmath711_strict(wmap_key="p_adapt")
    paths = pool["paths"]
    scores = pool["scores"]
    gids = pool["gids"]
    srcs = pool["srcs"]
    pids = pool["pids"]
    refs = pool["refs"]
    has_split_mask = np.asarray([s != "Hard-201" for s in srcs], dtype=bool)
    n_prob = len(paths)

    suite = build_p0_arm_suite(pool)
    taus_h8 = suite["taus_h8"]
    taus_h6 = suite["taus_h6"]
    taus_h4 = suite["taus_h4"]
    full_k8_tok = suite["full_k8_tok_vec"]
    common_kw = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

    # Add fair odd-layer lossless versions and per-trace F2R variants
    arms: dict[str, dict[str, Any]] = dict(suite["arms"])
    arms["Odd8"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h8, parent_policy_name="P", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7),
        base_parent_arm=arms["P"], arm_label="Odd8", **common_kw
    )
    arms["S_Odd8"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7),
        base_parent_arm=arms["Stable"], arm_label="S_Odd8", **common_kw
    )
    arms["K8_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h8, parent_policy_name="Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7),
        base_parent_arm=arms["K8"], arm_label="K8_Odd", **common_kw
    )
    arms["K6_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6), odd_checkpoints=(3, 5),
        base_parent_arm=arms["K6"], arm_label="K6_Odd", **common_kw
    )
    arms["K4_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h4, parent_policy_name="Exact_Stop", horizon=4, even_checkpoints=(2, 4), odd_checkpoints=(3,),
        base_parent_arm=arms["K4"], arm_label="K4_Odd", **common_kw
    )
    arms["K2_then_Exact8_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7),
        base_parent_arm=arms["K2_then_Exact8"], arm_label="K2_then_Exact8_Odd", **common_kw
    )
    arms["K2_then_Exact6_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h6, parent_policy_name="K2_then_Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6), odd_checkpoints=(3, 5),
        base_parent_arm=arms["K2_then_Exact6"], arm_label="K2_then_Exact6_Odd", **common_kw
    )
    arms["F2R2_LTT_per_trace"] = evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=2, horizon=8, batch_size=1, **common_kw)
    arms["F2R3_LTT_per_trace"] = evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=3, horizon=8, batch_size=1, **common_kw)

    # Full4 baseline
    arms["Full4"] = evaluate_policy_grid_p0(paths, scores, (2, 4), 4, taus_h4, "Full", **common_kw)
    arms["Full6"] = evaluate_policy_grid_p0(paths, scores, (2, 4, 6), 6, taus_h6, "Full", **common_kw)

    # Load E3 strict OOF arms
    npz = np.load(E3_NPZ_PATH)
    for key_prefix in ("S_Odd8_Q_lin", "S_Odd8_Prefix_lin", "S_Odd8_Joint_lin", "K2_Exact8_Odd_Joint_lin"):
        arms[f"{key_prefix}_OOF"] = {
            "policy": f"{key_prefix}_OOF",
            "acc": npz[f"{key_prefix}__acc"],
            "corr": npz[f"{key_prefix}__corr"],
            "tok": npz[f"{key_prefix}__tok"],
            "exit_k": npz[f"{key_prefix}__exit_k"],
        }

    # Additional external comparators
    pre_h8 = suite["pre_h8"]
    reas_k1 = evaluate_reas_native_k1_p0(paths, scores, taus_h8, horizon=8, **common_kw)
    ct_grid = evaluate_conformal_thinking_p0(paths, scores, (2, 4, 6, 8), taus_h8, horizon=8, **common_kw)
    ns_stream = evaluate_next_sample_stream_p0(paths, scores, (2, 4, 6, 8), horizon=8, precomputed=pre_h8, **common_kw)
    arms["ReASC_native_k1_LTT"] = reas_k1["ltt"]
    arms["CT_SelectiveRisk_LTT"] = ct_grid
    arms["NextSample_StreamMarginal_LTT"] = ns_stream

    f2r2_nat_b2 = evaluate_f2r_native_p0(paths, gids, scores, m_repeat=2, horizon=8, batch_size=2, **common_kw)
    f2r2_nat_b1 = evaluate_f2r_native_p0(paths, gids, scores, m_repeat=2, horizon=8, batch_size=1, **common_kw)
    f2r3_nat_b2 = evaluate_f2r_native_p0(paths, gids, scores, m_repeat=3, horizon=8, batch_size=2, **common_kw)
    f2r3_nat_b1 = evaluate_f2r_native_p0(paths, gids, scores, m_repeat=3, horizon=8, batch_size=1, **common_kw)

    # Precompute partial 5-cohort USD matrix for all E2/E4 gridded arms
    usd_mats = {nm: _compute_arm_prefix_usd_matrix(a, paths, has_split_mask) for nm, a in arms.items() if "exit_k" in a}

    # Splits: legacy 50/50 20-splits, strict 4-way 20-splits (matching E3 Cal/Eval), and 6-fold LOSO
    legacy_splits = [(f"sp{i}", *_make_group_split_positions(gids, i)) for i in range(20)]
    all_idx = np.arange(n_prob, dtype=np.int64)
    strict_splits = []
    for sp_i in range(20):
        non_ev, ev = partition_positions_by_gid(gids, all_idx, first_frac=0.70, seed=sp_i, salt="wp19_outer_eval")
        sp4 = build_strict_four_way_gid_split(gids, non_ev, ev, seed=sp_i, cal_frac_of_non_eval=0.56, learn_seed_offset=0)
        strict_splits.append((f"st{sp_i}", sp4["cal_pos"], sp4["eval_pos"]))
    loso_splits = [
        (
            h,
            np.asarray([i for i, s in enumerate(srcs) if s != h], dtype=np.int64),
            np.asarray([i for i, s in enumerate(srcs) if s == h], dtype=np.int64),
        )
        for h in DEVMATH_COHORTS
    ]

    e2_arms = (
        "P", "Odd8", "Stable", "S_Odd8",
        "S_Odd8_Q_lin_OOF", "S_Odd8_Prefix_lin_OOF", "S_Odd8_Joint_lin_OOF",
        "Full4", "K4", "K4_Odd", "Full6", "K6", "K6_Odd", "Full8", "K8", "K8_Odd",
        "K2_then_Exact6", "K2_then_Exact6_Odd", "K2_then_Exact8", "K2_then_Exact8_Odd",
        "K2_Exact8_Odd_Joint_lin_OOF",
    )
    parent_mapping = {
        "Odd8": "P", "S_Odd8": "Stable", "K8_Odd": "K8", "K6_Odd": "K6", "K4_Odd": "K4",
        "K2_then_Exact8_Odd": "K2_then_Exact8", "K2_then_Exact6_Odd": "K2_then_Exact6",
        "S_Odd8_Q_lin_OOF": "S_Odd8 (K4 E3)", "S_Odd8_Prefix_lin_OOF": "S_Odd8 (K4 E3)",
        "S_Odd8_Joint_lin_OOF": "S_Odd8 (K4 E3)", "K2_Exact8_Odd_Joint_lin_OOF": "K2_then_Exact8_Odd (K4 E3)",
    }

    e2_full: dict[str, Any] = {}
    for sname, sp_list, m_hyp in (
        ("legacy20_m80", legacy_splits, 80),
        ("legacy20_m320", legacy_splits, 320),
        ("strict4way_m80", strict_splits, 80),
        ("strict4way_m320", strict_splits, 320),
        ("loso_m80", loso_splits, 80),
        ("loso_m320", loso_splits, 320),
    ):
        tbl = {}
        for nm in e2_arms:
            row = _eval_ltt_table(
                arms[nm], sp_list, full_k8_tok, n_hypotheses=m_hyp, has_split_mask=has_split_mask, usd_mat=usd_mats.get(nm)
            )
            row["uses_dataset_metadata"] = False
            tbl[nm] = row
        e2_full[sname] = tbl

    # Fixed-threshold at Stable's chosen_idx (legacy20 M=80 & M=320)
    for m_hyp, key_out, ref_tbl_key in (
        (80, "fixed_tau_at_S_legacy20_m80", "legacy20_m80"),
        (320, "fixed_tau_at_S_legacy20_m320", "legacy20_m320"),
    ):
        _ = m_hyp
        ref_idxs = [sp["chosen_idx"] if sp["feasible"] else None for sp in e2_full[ref_tbl_key]["Stable"]["per_split_meta"]]
        fx_tbl = {}
        for nm in e2_arms:
            if arms[nm]["acc"].shape[0] != 40:
                continue
            fx_tbl[nm] = _eval_fixed_tau_ref(arms[nm], ref_idxs, legacy_splits, usd_mats.get(nm), has_split_mask)
        e2_full[key_out] = fx_tbl

    # E4 execution granularity pairs
    pair_specs = [
        ("P_odd", "P", "Odd8"),
        ("S_odd", "Stable", "S_Odd8"),
        ("K8_odd", "K8", "K8_Odd"),
        ("K6_odd", "K6", "K6_Odd"),
        ("K4_odd", "K4", "K4_Odd"),
        ("K2_Exact8_odd", "K2_then_Exact8", "K2_then_Exact8_Odd"),
        ("K2_Exact6_odd", "K2_then_Exact6", "K2_then_Exact6_Odd"),
        ("F2R2_per_trace", "F2R2_LTT", "F2R2_LTT_per_trace"),
        ("F2R3_per_trace", "F2R3_LTT", "F2R3_LTT_per_trace"),
    ]
    e4_pairs: dict[str, Any] = {}
    for reg_nm, sp_list, m_hyp in (
        ("legacy20_m80", legacy_splits, 80),
        ("legacy20_m320", legacy_splits, 320),
        ("loso_m320", loso_splits, 320),
    ):
        pdict = {}
        for label, o_nm, p_nm in pair_specs:
            ro = _eval_ltt_table(arms[o_nm], sp_list, full_k8_tok, n_hypotheses=m_hyp, has_split_mask=has_split_mask)
            rp = _eval_ltt_table(arms[p_nm], sp_list, full_k8_tok, n_hypotheses=m_hyp, has_split_mask=has_split_mask)
            o_tok = float(ro["cond_tok"] or 0.0)
            p_tok = float(rp["cond_tok"] or 0.0)
            dtok = p_tok - o_tok
            pdict[label] = {
                "orig_name": o_nm,
                "opt_name": p_nm,
                "orig_feas": f"{ro['n_feasible']}/{ro['n_splits']}",
                "opt_feas": f"{rp['n_feasible']}/{rp['n_splits']}",
                "orig_c100": ro["full_service_c100"],
                "opt_c100": rp["full_service_c100"],
                "orig_tok": round(o_tok, 1),
                "opt_tok": round(p_tok, 1),
                "delta_tok": round(dtok, 1),
                "pct_tok_saved": round(-100.0 * dtok / max(1.0, o_tok), 2),
            }
        e4_pairs[reg_nm] = pdict

    # Compute PACT net contribution after matching execution granularity (legacy20 M=80)
    s8_tok = float(e2_full["legacy20_m80"]["S_Odd8"]["cond_tok"] or 1.0)
    k2o_tok = float(e2_full["legacy20_m80"]["K2_then_Exact8"]["cond_tok"] or 1.0)
    k2p_tok = float(e2_full["legacy20_m80"]["K2_then_Exact8_Odd"]["cond_tok"] or 1.0)
    k6o_tok = float(e2_full["legacy20_m80"]["K6"]["cond_tok"] or 1.0)
    k6p_tok = float(e2_full["legacy20_m80"]["K6_Odd"]["cond_tok"] or 1.0)
    f2r3_b2 = float(e4_pairs["legacy20_m80"]["F2R3_per_trace"]["orig_tok"])
    f2r3_b1 = float(e4_pairs["legacy20_m80"]["F2R3_per_trace"]["opt_tok"])
    save_orig_k2 = 100.0 * (k2o_tok - s8_tok) / k2o_tok
    save_odd_k2 = 100.0 * (k2p_tok - s8_tok) / k2p_tok
    s8_320 = float(e2_full["legacy20_m320"]["S_Odd8"]["cond_tok"] or 1.0)
    k2o_320 = float(e2_full["legacy20_m320"]["K2_then_Exact8"]["cond_tok"] or 1.0)
    k2p_320 = float(e2_full["legacy20_m320"]["K2_then_Exact8_Odd"]["cond_tok"] or 1.0)
    k6o_320 = float(e2_full["legacy20_m320"]["K6"]["cond_tok"] or 1.0)
    k6p_320 = float(e2_full["legacy20_m320"]["K6_Odd"]["cond_tok"] or 1.0)
    save_orig_k2_320 = 100.0 * (k2o_320 - s8_320) / k2o_320
    save_odd_k2_320 = 100.0 * (k2p_320 - s8_320) / k2p_320

    pact_net = {
        "m80_vs_k2_orig_save_pct": round(save_orig_k2, 2),
        "m80_vs_k2_odd_save_pct": round(save_odd_k2, 2),
        "m80_granularity_explained_pct_of_gap": round(100.0 * (save_orig_k2 - save_odd_k2) / max(1e-6, save_orig_k2), 1),
        "m80_vs_k6_orig_save_pct": round(100.0 * (k6o_tok - s8_tok) / k6o_tok, 2),
        "m80_vs_k6_odd_save_pct": round(100.0 * (k6p_tok - s8_tok) / k6p_tok, 2),
        "m80_vs_f2r3_batch2_save_pct": round(100.0 * (f2r3_b2 - s8_tok) / f2r3_b2, 2),
        "m80_vs_f2r3_pertrace_save_pct": round(100.0 * (f2r3_b1 - s8_tok) / f2r3_b1, 2),
        "m320_vs_k2_orig_save_pct": round(save_orig_k2_320, 2),
        "m320_vs_k2_odd_save_pct": round(save_odd_k2_320, 2),
        "m320_vs_k6_orig_save_pct": round(100.0 * (k6o_320 - s8_320) / k6o_320, 2),
        "m320_vs_k6_odd_save_pct": round(100.0 * (k6p_320 - s8_320) / k6p_320, 2),
    }

    # Complete External Registry (Native + Matched-M + Random-K + Quarantined)
    ext_reg: dict[str, Any] = {
        "F2R2_native_batch2": {"type": "unfiltered_native", "legacy20": _eval_unfiltered_vec(f2r2_nat_b2, legacy_splits)},
        "F2R2_native_per_trace": {"type": "unfiltered_native", "legacy20": _eval_unfiltered_vec(f2r2_nat_b1, legacy_splits)},
        "F2R3_native_batch2": {"type": "unfiltered_native", "legacy20": _eval_unfiltered_vec(f2r3_nat_b2, legacy_splits)},
        "F2R3_native_per_trace": {"type": "unfiltered_native", "legacy20": _eval_unfiltered_vec(f2r3_nat_b1, legacy_splits)},
        "ReASC_native_k1_unfiltered": {"type": "unfiltered_native", "legacy20": _eval_unfiltered_vec(reas_k1["unfiltered"], legacy_splits)},
    }
    for nm in (
        "ASC_LTT", "ESC_LTT", "ReASC_LTT", "ReASC_native_k1_LTT",
        "DualThr_LTT", "CT_SelectiveRisk_LTT", "NextSample_StreamMarginal_LTT",
        "F2R2_LTT", "F2R2_LTT_per_trace", "F2R3_LTT", "F2R3_LTT_per_trace",
    ):
        ext_reg[nm] = {
            "type": "matched_M_LTT",
            "legacy20_m80": _eval_ltt_table(arms[nm], legacy_splits, full_k8_tok, n_hypotheses=80, has_split_mask=has_split_mask),
            "legacy20_m320": _eval_ltt_table(arms[nm], legacy_splits, full_k8_tok, n_hypotheses=320, has_split_mask=has_split_mask),
        }

    # Quarantined CT_MarginalError_LTT & NextSample_BatchAlloc & Random-K
    for m_key, m_hyp in (("legacy20_m80", 80), ("legacy20_m320", 320)):
        ct_m_rows, rk_pr_rows, rk_in_rows, nsb_rows = [], [], [], []
        preset_w = _uniform_mixture_for_budget(BUDGET_FRAC)
        for sp_i, (_t, ci, ei) in enumerate(legacy_splits):
            b_cal = BUDGET_FRAC * float(np.mean(full_k8_tok[ci]))
            b_eval = BUDGET_FRAC * float(np.mean(full_k8_tok[ei]))
            ct_sp = calibrate_conformal_thinking_split(ct_grid, ci, ei, alpha=ALPHA, budget_cap=b_cal)["CT_MarginalError_LTT"]
            ct_m_rows.append((bool(ct_sp["certified"] and ct_sp["mean_tok"] <= b_eval + 1e-6), float(ct_sp["correct_per_100"]), float(ct_sp["mean_tok"])))

            ks = _sample_random_ks_by_gid(gids, preset_w, seed=5000 + sp_i)
            ra, rc, rt = _assemble_k_tensors(suite["k_tensors_h8"], ks)
            rp = calibrate_ltt_arm_p0(ra[:, ci], rc[:, ci], rt[:, ci], ra[:, ei], rc[:, ei], rt[:, ei], (ALPHA,), n_hypotheses=m_hyp, budget_cap=b_cal)[ALPHA]
            rk_pr_rows.append((bool(rp["certified"] and rp["mean_tok"] <= b_eval + 1e-6), float(rp["correct_per_100"]), float(rp["mean_tok"])))

            ri = evaluate_random_k_independent_weights(suite["k_tensors_h8"], gids, ci, ei, full_k8_tok, alpha=ALPHA, budget_frac=BUDGET_FRAC, n_hypotheses=m_hyp, seed=7000 + sp_i)
            rk_in_rows.append((bool(ri["feasible"]), float(ri["correct_per_100"]), float(ri["mean_tok"])))

            nb = evaluate_next_sample_batch_alloc_p0(
                paths,
                scores,
                taus_h8,
                ci,
                ei,
                full_k8_tok,
                budget_frac=BUDGET_FRAC,
                alpha=ALPHA,
                horizon=8,
                precomputed=pre_h8,
                **common_kw,
            )
            nsb_rows.append((bool(nb["feasible"]), float(nb["correct_per_100"]), float(nb["mean_tok"])))

        for reg_nm, rlist, rtype in (
            ("CT_MarginalError_LTT", ct_m_rows, "quarantined_marginal_risk"),
            ("Random_K_preset", rk_pr_rows, "matched_M_LTT_preset_weights"),
            ("Random_K_indep_weights", rk_in_rows, "matched_M_LTT_indep_weights"),
            ("NextSample_BatchAlloc_LTT", nsb_rows, "quarantined_batch_oracle"),
        ):
            ext_reg.setdefault(reg_nm, {"type": rtype})
            ext_reg[reg_nm][m_key] = {
                "n_splits": len(rlist),
                "n_feasible": sum(1 for f, _, _ in rlist if f),
                "full_service_c100": round(float(np.mean([c if f else 0.0 for f, c, _ in rlist])), 4),
                "full_service_tok": round(float(np.mean([t if f else 0.0 for f, _, t in rlist])), 1),
            }

    all_cohorts = load_all_diagnostic_cohorts()
    case_audit = audit_case_logprobs_availability(all_cohorts)

    payload = {
        "schema_version": "wp19_e2_e4_fairness_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reused_issue85_archives": {
            "layer2_ablations": "results/pact_wp18/issue85_p1_dev/ablations_and_10pct_diagnosis.json",
            "layer3_sc_direct_net_utility_shuffles": "results/pact_wp18/issue85_p1_dev/baseline_registry.json",
            "note": "Reused without redundant recomputation per Issue #87 E2/E4.",
        },
        "usd_proxy_scope_note": "cond_usd_5cohort_per_1k averages over the 5 cohorts with prompt/output split (excludes Hard-201, n=201).",
        "parent_mapping": parent_mapping,
        "e2_full_matrix": e2_full,
        "e4_granularity_pairs": e4_pairs,
        "e4_pact_net_contribution": pact_net,
        "e4_external_registry": ext_reg,
        "case_logprobs_audit": case_audit,
    }
    _write_json(OUT_DIR / "e2_e4_fairness_and_matrix.json", payload)
    _write_e2_e4_md(payload)
    print(f"E2/E4 completed in {payload['elapsed_s']}s -> {OUT_DIR}")
    print("E4 net contribution:", json.dumps(pact_net, indent=2))


if __name__ == "__main__":
    main()
