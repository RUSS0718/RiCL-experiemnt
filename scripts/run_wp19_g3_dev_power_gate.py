"""WP19 G3: Deterministic Candidate/Control Selection Log, 10,000-Rep Joint Power Gate, & Read-Only E9 Inventory.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``
  - ``results/pact_wp17/``

Outputs under ``results/pact_wp19/g3_dev_power_gate/``:
  - ``wp19_selection_log.json``
  - ``g3_dev_power_gate_10k.json``
  - ``WP19_PREREGISTRATION_DRAFT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    assert_vectorized_ltt_parity,
    build_bootstrap_weights,
    build_fixed40_grid,
    calibrate_ltt_arm_p0,
    compute_missing_retry_bounds,
    evaluate_conformal_thinking_p0,
    evaluate_f2r_p0,
    evaluate_next_sample_stream_p0,
    evaluate_policy_grid_p0,
    evaluate_random_k_independent_weights,
    evaluate_reas_native_k1_p0,
    extract_k4_feature_matrix,
    precompute_max_allowed_errors,
)
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.power_gate import run_wp19_joint_power_gate_pair
from ricl_experiment.pact.stopping_theory import evaluate_lossless_odd_certificate_general_p0
from ricl_experiment.pact.wp19_learn import (
    build_strict_oof_k4_learn_arm,
    extract_question_text_feature_matrix,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_0_grading_audit import _build_graded_seq, _grade_seq_traces
from scripts.run_wp18_18_1_mainline_offline import (
    _assemble_k_tensors,
    _make_group_split_positions,
    _sample_random_ks_by_gid,
    _uniform_mixture_for_budget,
)
from scripts.run_wp18_issue85_p0_audit import _load_pilot300_bundle, _write_json
from scripts.run_wp18_issue85_p1_dev import build_p0_arm_suite, load_devmath711_strict
from scripts.run_wp18_pilot300_eval import TRACES_PATH as PILOT_TRACES_PATH
from scripts.run_wp19_e3_learn import load_devmath711_question_texts
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl, sha256_file

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "g3_dev_power_gate"
E3_JSON_PATH = REPO_ROOT / "results" / "pact_wp19" / "e3_learn_nofeatures" / "e3_metadata_free_learn.json"
E3_NPZ_PATH = REPO_ROOT / "results" / "pact_wp19" / "e3_learn_nofeatures" / "e3_oof_frozen_arms.npz"
RESERVE_PATH = REPO_ROOT / "results" / "pact_wp18" / "pilot300" / "dataset" / "pilot300_reserve_1996.jsonl"
PILOT_PROBS_PATH = REPO_ROOT / "results" / "pact_wp18" / "pilot300" / "dataset" / "pilot300_problems.jsonl"

ALPHA = 0.15
BUDGET_FRAC = 0.65
GAMMA_TARGET = 80.0
N_CAL = 600
N_EVAL = 1100
SIM_REPS = 10_000
SIM_CHUNK = 500
N_BOOT = 2000

PAIRED_571_COHORTS: tuple[str, ...] = (
    "Hard-201",
    "fresh2025",
    "BlindDeepMath-100",
    "Blind2026-90",
    "P1_Blind120",
)

E9_TARGETS: dict[str, int] = {
    "omni_short": 1336,     # 165 + 413 + 758
    "olympiadbench": 326,   # 40 + 101 + 185
    "math500": 278,         # 35 + 86 + 157
}

QUALIFIED_FREE_CONTROLS: tuple[str, ...] = (
    "K2_then_Exact8_Odd",
    "K6_Odd",
    "K2_then_Exact6_Odd",
    "F2R3_LTT_per_trace",
    "F2R2_LTT_per_trace",
    "NextSample_StreamMarginal_LTT",
    "ReASC_LTT",
    "ReASC_native_k1_LTT",
    "DualThr_LTT",
    "CT_SelectiveRisk_LTT",
    "ESC_LTT",
    "Random_K_preset",
    "Random_K_indep_weights",
)

QUARANTINED_CONTROLS: dict[str, str] = {
    "CT_MarginalError_LTT": "Uses marginal risk denominator (E[W]/N) instead of selective answered risk (sum(W)/sum(D)).",
    "NextSample_BatchAlloc_LTT": "Requires whole-batch offline horizon allocation across Eval problems (non-streaming oracle).",
    "B2_DifficultyOnly_Odd8_extraMeta": "Consumes dataset difficulty/source metadata forbidden in primary metadata-free track.",
    "CASE": "Requires token logprobs absent from all frozen API trace logs (has_logprobs=False).",
}


def _dedup_keep_order(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    for x in items:
        if x not in out:
            out.append(x)
    return out


def _dedup_pairs(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for p in pairs:
        if p not in out:
            out.append(p)
    return out


def _make_cost_lookup(cmap: Mapping[str, float]) -> Callable[[Mapping[str, Any]], float]:
    def _lookup(tr: Mapping[str, Any]) -> float:
        return float(cmap[str(tr["trace_key"])])

    return _lookup


def _eval_control_for_ranking(
    arm_name: str,
    arms: Mapping[str, Mapping[str, Any]],
    k_tensors_h8: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    gids: Sequence[str],
    full_k8_tok: np.ndarray,
    split_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    n_hypotheses: int,
) -> dict[str, Any]:
    """Evaluate one qualified control across 20 DevMath-711 splits per Issue #87 §4 selection metrics."""
    feas_flags: list[bool] = []
    full_c100s: list[float] = []
    cond_c100s: list[float] = []
    cond_toks: list[float] = []
    hit_toks: list[float] = []
    preset_w = _uniform_mixture_for_budget(BUDGET_FRAC)

    for sp_i, (ci, ei) in enumerate(split_pairs):
        b_cal = BUDGET_FRAC * float(np.mean(full_k8_tok[ci]))
        b_eval = BUDGET_FRAC * float(np.mean(full_k8_tok[ei]))
        if arm_name == "Random_K_preset":
            ks = _sample_random_ks_by_gid(gids, preset_w, seed=5000 + sp_i)
            ra, rc, rt = _assemble_k_tensors(k_tensors_h8, ks)
            res = calibrate_ltt_arm_p0(
                ra[:, ci], rc[:, ci], rt[:, ci], ra[:, ei], rc[:, ei], rt[:, ei],
                (ALPHA,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True
            )[ALPHA]
            ev_tok = float(res["mean_tok"])
            ev_c100 = float(res["correct_per_100"])
            feas = bool(res["certified"] and res["n_acc"] > 0 and ev_tok <= b_eval + 1e-6)
        elif arm_name == "Random_K_indep_weights":
            ri = evaluate_random_k_independent_weights(
                k_tensors_h8, gids, ci, ei, full_k8_tok,
                alpha=ALPHA, budget_frac=BUDGET_FRAC, n_hypotheses=n_hypotheses, seed=7000 + sp_i
            )
            ev_tok = float(ri["mean_tok"])
            ev_c100 = float(ri["correct_per_100"])
            feas = bool(ri["feasible"])
        else:
            arm = arms[arm_name]
            acc = np.asarray(arm["acc"], dtype=bool)
            corr = np.asarray(arm["corr"], dtype=bool)
            tok = np.asarray(arm["tok"], dtype=np.float64)
            res = calibrate_ltt_arm_p0(
                acc[:, ci], corr[:, ci], tok[:, ci], acc[:, ei], corr[:, ei], tok[:, ei],
                (ALPHA,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True
            )[ALPHA]
            ev_tok = float(res["mean_tok"])
            ev_c100 = float(res["correct_per_100"])
            feas = bool(res["certified"] and res["n_acc"] > 0 and ev_tok <= b_eval + 1e-6)

        feas_flags.append(feas)
        full_c100s.append(ev_c100 if feas else 0.0)
        if feas:
            cond_c100s.append(ev_c100)
            cond_toks.append(ev_tok)
            if ev_c100 >= GAMMA_TARGET - 1e-12:
                hit_toks.append(ev_tok)

    n_sp = len(split_pairs)
    n_hit = len(hit_toks)
    hit_rate = n_hit / float(max(1, n_sp))
    mean_cost_hit = float(np.mean(hit_toks)) if hit_toks else None
    return {
        "arm_name": arm_name,
        "n_splits": n_sp,
        "n_feasible": sum(int(f) for f in feas_flags),
        "feas_rate": round(sum(int(f) for f in feas_flags) / float(max(1, n_sp)), 4),
        "target_hit_count_gamma80": n_hit,
        "target_hit_rate_gamma80": round(hit_rate, 4),
        "mean_cost_on_hit": round(mean_cost_hit, 1) if mean_cost_hit is not None else None,
        "full_service_mean_c100": round(float(np.mean(full_c100s)), 4),
        "cond_mean_c100": round(float(np.mean(cond_c100s)), 4) if cond_c100s else None,
        "cond_mean_tok": round(float(np.mean(cond_toks)), 1) if cond_toks else None,
    }


def _rank_controls(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rank qualified controls per Issue #87 §4: target_hit_rate DESC -> mean_cost_on_hit ASC -> C100 DESC -> name ASC."""
    def _sort_key(r: Mapping[str, Any]) -> tuple[float, float, float, str]:
        mc = float(r["mean_cost_on_hit"]) if r["mean_cost_on_hit"] is not None else math.inf
        return (-float(r["target_hit_rate_gamma80"]), mc, -float(r["full_service_mean_c100"]), str(r["arm_name"]))

    ranked = [dict(r) for r in sorted(rows, key=_sort_key)]
    for idx, r in enumerate(ranked, start=1):
        r["rank"] = idx
    return ranked


def _audit_e9_reserve_inventory() -> dict[str, Any]:
    """Read-only inventory audit of pilot300_reserve_1996.jsonl vs E9 targets (1336/326/278 = 1940)."""
    if not RESERVE_PATH.is_file():
        raise FileNotFoundError(f"Missing reserve pool: {RESERVE_PATH}")
    if not PILOT_PROBS_PATH.is_file():
        raise FileNotFoundError(f"Missing pilot300 problems: {PILOT_PROBS_PATH}")

    res_rows = load_jsonl(RESERVE_PATH)
    pil_rows = load_jsonl(PILOT_PROBS_PATH)
    res_gids = {str(r["question_group_id"]) for r in res_rows}
    pil_gids = {str(r["question_group_id"]) for r in pil_rows}
    res_fps = {str(r["fingerprint"]) for r in res_rows if r.get("fingerprint")}
    pil_fps = {str(r["fingerprint"]) for r in pil_rows if r.get("fingerprint")}

    gid_overlap = len(res_gids & pil_gids)
    fp_overlap = len(res_fps & pil_fps)
    src_counts = dict(sorted(collections.Counter(str(r.get("source_pool", "unknown")) for r in res_rows).items()))
    surplus = {k: int(src_counts.get(k, 0)) - int(tgt) for k, tgt in E9_TARGETS.items()}
    sufficient = all(v >= 0 for v in surplus.values()) and (len(res_rows) >= sum(E9_TARGETS.values()))

    if gid_overlap != 0 or fp_overlap != 0:
        raise AssertionError(f"E9 reserve overlap detected with pilot300: gid_overlap={gid_overlap}, fp_overlap={fp_overlap}")
    if not sufficient:
        raise AssertionError(f"E9 reserve inventory below target: counts={src_counts}, targets={E9_TARGETS}")

    return {
        "reserve_path": str(RESERVE_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "reserve_sha256": sha256_file(RESERVE_PATH),
        "pilot300_problems_path": str(PILOT_PROBS_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "pilot300_problems_sha256": sha256_file(PILOT_PROBS_PATH),
        "reserve_total": len(res_rows),
        "reserve_unique_gids": len(res_gids),
        "pilot300_total": len(pil_rows),
        "gid_overlap_with_pilot300": gid_overlap,
        "fingerprint_overlap_with_pilot300": fp_overlap,
        "source_pool_counts": src_counts,
        "e9_targets": dict(E9_TARGETS),
        "e9_target_total": sum(E9_TARGETS.values()),
        "surplus_by_source": surplus,
        "inventory_sufficient_for_e9": sufficient,
    }


def _build_pilot300_arms_and_costs() -> dict[str, Any]:
    """Load strictly read-only Pilot-300 (n=300) and evaluate S_Odd8, K2_then_Exact8_Odd, K6_Odd under actual USD."""
    p3_lock, p3_bun, p3_ref, _, p3_maps = _load_pilot300_bundle()
    raw_p3_traces = load_jsonl(PILOT_TRACES_PATH)
    s2b_map = p3_maps["s2b"]
    meta_map = p3_maps["meta"]
    prm_lat_map = {
        tk: float(s2b_map[tk]["latency_ms"])
        for tk, mrow in meta_map.items()
        if (not mrow.get("skip_prm")) and tk in s2b_map
    }
    prm_trunc_map = {tk: bool(row.get("token_truncated")) for tk, row in s2b_map.items()}
    bounds = compute_missing_retry_bounds(
        raw_p3_traces,
        p3_lock["cost_table_usd"],
        prm_lat_map,
        lambda tr: "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash",
        prm_trunc_map=prm_trunc_map,
    )
    paths, scores, refs = [], [], []
    for pid, seq in zip(p3_bun.pids, p3_bun.paths, strict=True):
        ref = p3_ref.get(str(pid))
        hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
        gseq = _build_graded_seq(seq, hits)
        paths.append(gseq)
        scores.append([float(t["ep1_prob"]) for t in gseq])
        refs.append(ref)

    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    out_by_bound: dict[str, Any] = {}
    for bkey in ("recorded_lower", "median_retry_mid"):
        cmap = bounds["cost_maps"][bkey]
        cfn = _make_cost_lookup(cmap)
        ckw = {
            "cluster_mode": "v2_online",
            "angle_mode": "strict",
            "pids": list(p3_bun.pids),
            "refs": refs,
            "needs_audit_policy": "keep_orig",
            "trace_cost_fn": cfn,
        }
        arm_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "S", het_tier1_agree=True, **ckw)
        arm_k2 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "K2_then_Exact_Stop", het_tier1_agree=True, **ckw)
        arm_k6 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6), 6, taus6, "Exact_Stop", het_tier1_agree=True, **ckw)
        arms = {
            "S_Odd8": evaluate_lossless_odd_certificate_general_p0(
                paths, scores, taus8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
                odd_checkpoints=(3, 5, 7), base_parent_arm=arm_s, arm_label="S_Odd8", **ckw
            ),
            "K2_then_Exact8_Odd": evaluate_lossless_odd_certificate_general_p0(
                paths, scores, taus8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8),
                odd_checkpoints=(3, 5, 7), base_parent_arm=arm_k2, arm_label="K2_then_Exact8_Odd", **ckw
            ),
            "K6_Odd": evaluate_lossless_odd_certificate_general_p0(
                paths, scores, taus6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6),
                odd_checkpoints=(3, 5), base_parent_arm=arm_k6, arm_label="K6_Odd", **ckw
            ),
        }
        k8_usd = np.asarray([sum(cfn(t) for t in seq[:8]) for seq in paths], dtype=np.float64)
        out_by_bound[bkey] = {"arms": arms, "k8_usd": k8_usd}
    return out_by_bound


def _write_prereg_draft_md(sel_log: dict[str, Any], gate_payload: dict[str, Any]) -> None:
    dec = gate_payload["g3_decision"]
    b_free = sel_log["locked_arms"]["B_primary_free"]
    b_all = sel_log["locked_arms"]["B_primary_with_learn"]
    a_free = sel_log["locked_arms"]["A_free_anchor"]
    a_rule = sel_log["locked_arms"]["A_rule_selected"]
    lp = sel_log["locked_arms"]["locked_primary_pair"]
    inv = gate_payload["e9_reserve_inventory"]

    lines = [
        "# WP19 独立预注册草案与 G3 开发功效门禁报告（离线阶段 · 0 API / 0 GPU）",
        "",
        f"- **Git HEAD**：`{gate_payload['git_head']}` · **UTC**：`{gate_payload['generated_utc']}`",
        f"- **G3 开发功效门禁裁决**：**`{dec['verdict']}`**",
        f"- **唯一锁定主检验对（Issue #87 §4 同信息公平裁决）**：`{lp['A']} vs {lp['B']}`",
        f"- **裁决依据摘要**：{dec['reason_zh']}",
        "- **执行范围红线**：当前仅完成离线开发门（G3 前置模拟）与 E9 备选池只读盘点，**严禁在未经明确批准前启动 T5 / 独立 Cal / T9 在线采集或 API 计费**；历史 WP18 Pilot-300 预注册筛查结果仍维持 **FAIL**。",
        "",
        "## 一、严格依 Issue #87 §4 规则锁定的候选臂与对照排序",
        "",
        f"- **PACT-Free 零方差锚点 (`A_free_anchor`)**：`{a_free}`",
        f"- **E3 规则数值晋级候选 (`A_rule_selected`)**：`{a_rule}`（说明：在严格 4 路 `M=320` 上因 1 个划分可行性挽救满足 `pooled_c100 76.21 >= 75.94` 且 `tok 54174 < 56644`，但种子波动 `±1.52 pp`、条件可行 `C100` 及 `LOSO M=320 C100` 均略低于 `S_Odd8`；因此 G3 并列评估 `S_Odd8`、`S_Odd8_Q_lin_OOF` 与最低成本无元数据学习臂 `S_Odd8_Joint_lin_OOF`）。",
        f"- **Pool 1（零训练无元数据合格对照）首位 (`B_primary_free`)**：`{b_free}`（Pool 1 最高 `C100` 对照：`{sel_log['pool1_free_controls_m320']['highest_c100_control']}`）",
        f"- **Pool 2（含同信息无元数据学习对照）首位 (`B_primary_with_learn`)**：`{b_all}`（Pool 2 最高 `C100` 对照：`{sel_log['pool2_all_metadata_free_m320']['highest_c100_control']}`）",
        "",
        "### Pool 2 合格无元数据对照客观排序表（DevMath-711 `50/50`, `M=320`, `alpha=15%`, `cap=0.65×K8`, `gamma=80`）",
        "",
        "| 排名 | 对照臂 | 可行划分 (/20) | 达标划分 `C100≥80` (/20) | 达标均费 (Tok) | 全流 `C100` | 条件均值 `Tok` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sel_log["pool2_all_metadata_free_m320"]["ranked"]:
        mch = f"{r['mean_cost_on_hit']:.0f}" if r["mean_cost_on_hit"] is not None else "NA"
        ctk = f"{r['cond_mean_tok']:.0f}" if r["cond_mean_tok"] is not None else "NA"
        lines.append(
            f"| {r['rank']} | `{r['arm_name']}` | {r['n_feasible']}/20 | **{r['target_hit_count_gamma80']}/20** ({100*r['target_hit_rate_gamma80']:.0f}%) | "
            f"{mch} | {r['full_service_mean_c100']:.2f} | {ctk} |"
        )

    lines.extend([
        "",
        "## 二、G3 开发功效门禁：10,000 次 `600 Cal + 1,100 Eval` 联合重采（`M=320` 主档与 `M=80` 敏感性）",
        "",
        "- **门禁硬门槛（Issue #87 §5）**：联合可行率 `p_joint_feasible ≥ 0.90` **且** 计入全部不可行/风险超限轮次后的唯一主检验无条件通过率 `p_wp19_primary_uncond ≥ 0.80`（同时要求双臂评估风险 `≤ 15%`、配对 `ΔC100` 95% Tango 下界 `> −2 pp` 且费用比 `ρ=A/B` 95% Bootstrap 上界 `< 0.90`）。",
        "",
        "| 情景 / 对比 (`A vs B`) | 联合可行 `≥90%` | 仅A可行/B不可行 | Tango `>-2pp` | 费用比上界 `<0.90` | **无条件主检验功效 `≥80%`** | 联合可行均值 `ΔC100` / `ρ` | 门禁 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for reg_key, reg_label in (
        ("S0_nominal_padapt_m320", "S0_padapt_M320"),
        ("S0_nominal_padapt_m80", "S0_padapt_M80"),
        ("S1_cost_long_tail_m320", f"S1_Tail(σ={gate_payload['stress_calibration']['s1_sigma_used']:.3f})"),
        ("S2a_attenuation_20pct_m320", "S2a_Atten20%"),
        ("S2b_attenuation_35pct_m320", "S2b_Atten35%"),
        ("S3_pzs_571_m320", "S3_pzs571_M320"),
        ("S4_pilot300_actual_usd_lower_m320", "S4_PilotUSD_Low"),
        ("S4_pilot300_actual_usd_mid_m320", "S4_PilotUSD_Mid"),
    ):
        for pair_key, r in gate_payload["regimes"][reg_key].items():
            dc = f"{r['jf_delta_c100_mean_pp']:+.2f} pp" if r["jf_delta_c100_mean_pp"] is not None else "NA"
            rh = f"{r['jf_rho_mean']:.4f}" if r["jf_rho_mean"] is not None else "NA"
            st = "PASS" if r["g3_primary_power_gate_pass"] else "FAIL"
            lines.append(
                f"| `{reg_label} :: {pair_key}` | {100*r['p_joint_feasible']:.1f}% | {100*r['p_a_only_feasible_b_infeas']:.1f}% | "
                f"{100*r['p_tango_noninf_gt_m2']:.1f}% | {100*r['p_ratio_ci95_lt_090']:.1f}% | "
                f"**{100*r['p_wp19_primary_uncond']:.1f}%** | {dc} / {rh} | **{st}** |"
            )

    lines.extend([
        "",
        "## 三、E9 独立数学确认池只读库存核验（不启动采集）",
        "",
        f"- **备选池文件**：`{inv['reserve_path']}`（SHA-256: `{inv['reserve_sha256']}`）",
        f"- **Pilot-300 参照文件**：`{inv['pilot300_problems_path']}`（SHA-256: `{inv['pilot300_problems_sha256']}`）",
        f"- **隔离核验**：备选池共 `{inv['reserve_total']}` 题（唯一 GID `{inv['reserve_unique_gids']}`），与 Pilot-300 的 GID 重叠 = **`{inv['gid_overlap_with_pilot300']}`**、题面指纹重叠 = **`{inv['fingerprint_overlap_with_pilot300']}`**。",
        "",
        "| 题源 (`source_pool`) | E9 规划目标 (`T5+Cal+T9`) | 现存可用量 | 余量 | 状态 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for src, tgt in inv["e9_targets"].items():
        avail = inv["source_pool_counts"].get(src, 0)
        sur = inv["surplus_by_source"][src]
        lines.append(f"| `{src}` | {tgt} | {avail} | {sur:+d} | {'充足' if sur >= 0 else '不足'} |")
    lines.append(f"| **合计** | **{inv['e9_target_total']}** | **{inv['reserve_total']}** | **{inv['reserve_total'] - inv['e9_target_total']:+d}** | **{'全部充足' if inv['inventory_sufficient_for_e9'] else '不足'}** |")

    lines.extend([
        "",
        "## 四、实费口径、T5 预筛停止规则与主检验边界（供后续若调整主对照/重启确认时沿用）",
        "",
        "- **实际美元计费口径**：主评估单位为全量实付美元，含输入、含推理输出、重试消耗、已发未读请求、PRM GPU 耗时折算与分配器推理；若新日志出现缺账，仅在发生时补做 P90 与协议上限敏感性。",
        "- **固定假设族**：Fixed40 门槛网格、`m=1`、`delta=0.10`、主设计最多 8 臂 × 40 门槛 (`M=320`)，重复臂不回收多重性额度；所有学习器必须在进入独立 `Cal` 前完全冻结。",
        "- **当前离线建议**：严格按照 Issue #87 §5–§6 停止条件执行——在平等执行粒度下，客观选出的最强无元数据对照（如 `K2_then_Exact8_Odd`）与 `S_Odd8` 费用比约为 `0.96–0.98×`（无法稳定满足 `< 0.90` 上界），而对 `K6_Odd` 或弱评分器 `p_zs` 场景下节费与可行域扩张显著；因此当前应停留在离线阶段汇报完整边界与理论发现，未经用户明确决策变更主检验阈值或主对照范围前，**不启动 T5/Cal/T9 新采集**。",
    ])

    (OUT_DIR / "WP19_PREREGISTRATION_DRAFT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not E3_JSON_PATH.is_file() or not E3_NPZ_PATH.is_file():
        raise FileNotFoundError(f"Missing E3 artifacts: {E3_JSON_PATH}, {E3_NPZ_PATH}")

    e3_json = json.loads(E3_JSON_PATH.read_text(encoding="utf-8"))
    cohorts = load_all_diagnostic_cohorts()
    pool711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    paths = pool711["paths"]
    scores = pool711["scores"]
    gids = pool711["gids"]
    pids = pool711["pids"]
    refs = pool711["refs"]

    suite = build_p0_arm_suite(pool711)
    taus_h8 = suite["taus_h8"]
    taus_h6 = suite["taus_h6"]
    full_k8_tok = suite["full_k8_tok_vec"]
    pre_h8 = suite["pre_h8"]
    common_kw = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

    arms: dict[str, dict[str, Any]] = dict(suite["arms"])
    arms["S_Odd8"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
        odd_checkpoints=(3, 5, 7), base_parent_arm=arms["Stable"], arm_label="S_Odd8", **common_kw
    )
    arms["K6_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6),
        odd_checkpoints=(3, 5), base_parent_arm=arms["K6"], arm_label="K6_Odd", **common_kw
    )
    arms["K2_then_Exact8_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8),
        odd_checkpoints=(3, 5, 7), base_parent_arm=arms["K2_then_Exact8"], arm_label="K2_then_Exact8_Odd", **common_kw
    )
    arms["K2_then_Exact6_Odd"] = evaluate_lossless_odd_certificate_general_p0(
        paths, scores, taus_h6, parent_policy_name="K2_then_Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6),
        odd_checkpoints=(3, 5), base_parent_arm=arms["K2_then_Exact6"], arm_label="K2_then_Exact6_Odd", **common_kw
    )
    arms["F2R2_LTT_per_trace"] = evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=2, horizon=8, batch_size=1, **common_kw)
    arms["F2R3_LTT_per_trace"] = evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=3, horizon=8, batch_size=1, **common_kw)
    arms["ReASC_native_k1_LTT"] = evaluate_reas_native_k1_p0(paths, scores, taus_h8, horizon=8, **common_kw)["ltt"]
    arms["CT_SelectiveRisk_LTT"] = evaluate_conformal_thinking_p0(paths, scores, (2, 4, 6, 8), taus_h8, horizon=8, **common_kw)
    arms["NextSample_StreamMarginal_LTT"] = evaluate_next_sample_stream_p0(paths, scores, (2, 4, 6, 8), horizon=8, precomputed=pre_h8, **common_kw)

    npz = np.load(E3_NPZ_PATH)
    for k_pref in ("S_Odd8_Q_lin", "S_Odd8_Prefix_lin", "S_Odd8_Joint_lin", "K2_Exact8_Odd_Joint_lin"):
        arms[f"{k_pref}_OOF"] = {
            "policy": f"{k_pref}_OOF",
            "acc": npz[f"{k_pref}__acc"],
            "corr": npz[f"{k_pref}__corr"],
            "tok": npz[f"{k_pref}__tok"],
            "exit_k": npz[f"{k_pref}__exit_k"],
        }

    # 1. Mandatory vectorized LTT parity guard before any 10,000-rep Monte Carlo run
    assert_vectorized_ltt_parity(
        arms["S_Odd8"]["acc"], arms["S_Odd8"]["corr"], arms["S_Odd8"]["tok"], full_k8_tok,
        n_cal=N_CAL, alpha=ALPHA, budget_frac=BUDGET_FRAC, n_hypotheses=320, n_checks=20, seed=20261215,
    )
    assert_vectorized_ltt_parity(
        arms["K2_then_Exact8_Odd"]["acc"], arms["K2_then_Exact8_Odd"]["corr"], arms["K2_then_Exact8_Odd"]["tok"], full_k8_tok,
        n_cal=N_CAL, alpha=ALPHA, budget_frac=BUDGET_FRAC, n_hypotheses=320, n_checks=20, seed=20261216,
    )

    # 2. Deterministic Candidate A & Comparator B Selection Log (Issue #87 §4)
    legacy_splits = [_make_group_split_positions(gids, s) for s in range(20)]
    pool1_m320_raw = [
        _eval_control_for_ranking(nm, arms, suite["k_tensors_h8"], gids, full_k8_tok, legacy_splits, n_hypotheses=320)
        for nm in QUALIFIED_FREE_CONTROLS
    ]
    pool1_m320_ranked = _rank_controls(pool1_m320_raw)
    pool1_m80_raw = [
        _eval_control_for_ranking(nm, arms, suite["k_tensors_h8"], gids, full_k8_tok, legacy_splits, n_hypotheses=80)
        for nm in QUALIFIED_FREE_CONTROLS
    ]
    pool1_m80_ranked = _rank_controls(pool1_m80_raw)

    k2_learn_m320 = _eval_control_for_ranking("K2_Exact8_Odd_Joint_lin_OOF", arms, suite["k_tensors_h8"], gids, full_k8_tok, legacy_splits, n_hypotheses=320)
    k2_learn_m80 = _eval_control_for_ranking("K2_Exact8_Odd_Joint_lin_OOF", arms, suite["k_tensors_h8"], gids, full_k8_tok, legacy_splits, n_hypotheses=80)
    pool2_m320_ranked = _rank_controls([*pool1_m320_raw, k2_learn_m320])
    pool2_m80_ranked = _rank_controls([*pool1_m80_raw, k2_learn_m80])

    b_primary_free = pool1_m320_ranked[0]["arm_name"]
    b_primary_with_learn = pool2_m320_ranked[0]["arm_name"]
    p1_hi_c100 = max(pool1_m320_ranked, key=lambda r: (r["full_service_mean_c100"], -r["rank"]))["arm_name"]
    p2_hi_c100 = max(pool2_m320_ranked, key=lambda r: (r["full_service_mean_c100"], -r["rank"]))["arm_name"]

    if b_primary_free not in arms:
        raise AssertionError(f"Selected B_primary_free={b_primary_free!r} has no static (T, N) tensor for 10k MC.")

    e3_promo = e3_json["promotion_decision"]
    a_rule_raw = str(e3_promo["locked_A_by_rule"])
    a_rule_selected = "S_Odd8" if a_rule_raw == "PACT_Free_S_Odd8" else f"{a_rule_raw}_OOF"
    locked_A = a_rule_selected
    locked_B = b_primary_with_learn if locked_A != "S_Odd8" else b_primary_free
    locked_pair_key = f"{locked_A}_vs_{locked_B}"

    sel_log: dict[str, Any] = {
        "schema_version": "wp19_selection_log_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "selection_rule_spec": {
            "source": "Issue #87 Section 4 (deterministic, zero post-hoc savings selection)",
            "tie_breaker": [
                "target_hit_rate_gamma80 DESC",
                "mean_cost_on_hit ASC",
                "full_service_mean_c100 DESC",
                "arm_name ASC",
            ],
            "alpha": ALPHA,
            "budget_frac": BUDGET_FRAC,
            "gamma_target": GAMMA_TARGET,
            "primary_M": 320,
        },
        "candidate_A_audit": {
            "e3_promotion_decision": e3_promo,
            "caveat_on_rule_selected_learn": (
                "S_Odd8_Q_lin passes strict 4-way M=320 pooled C100 (76.21 vs 75.94) via 1-split feasibility rescue "
                "with high seed SD (+/-1.52 pp), while PACT_Free_S_Odd8 leads on conditional C100 (79.94 vs 79.38), "
                "M=80 (81.29 vs 80.61), and LOSO M=320 (82.33 vs 81.72). Under equal-information adjudication, "
                f"locked primary pair is {locked_A} vs {locked_B}; Free/diagnostic pairs are logged alongside."
            ),
        },
        "locked_arms": {
            "A_free_anchor": "S_Odd8",
            "A_rule_selected": a_rule_selected,
            "A_learn_lowest_cost": "S_Odd8_Joint_lin_OOF",
            "B_primary_free": b_primary_free,
            "B_primary_with_learn": b_primary_with_learn,
            "locked_primary_pair": {
                "A": locked_A,
                "B": locked_B,
                "pair_key": locked_pair_key,
                "equal_information_adjudication": True,
            },
            "auxiliary_reference_controls": [
                "K2_then_Exact8_Odd",
                "K6_Odd",
                "F2R3_LTT_per_trace",
                "NextSample_StreamMarginal_LTT",
                "K2_Exact8_Odd_Joint_lin_OOF",
            ],
        },
        "quarantined_controls": QUARANTINED_CONTROLS,
        "pool1_free_controls_m320": {"winner": b_primary_free, "highest_c100_control": p1_hi_c100, "ranked": pool1_m320_ranked},
        "pool1_free_controls_m80": {"winner": pool1_m80_ranked[0]["arm_name"], "ranked": pool1_m80_ranked},
        "pool2_all_metadata_free_m320": {"winner": b_primary_with_learn, "highest_c100_control": p2_hi_c100, "ranked": pool2_m320_ranked},
        "pool2_all_metadata_free_m80": {"winner": pool2_m80_ranked[0]["arm_name"], "ranked": pool2_m80_ranked},
    }
    _write_json(OUT_DIR / "wp19_selection_log.json", sel_log)
    print(f"Selection log written: B_free={b_primary_free}, B_with_learn={b_primary_with_learn}, A_rule={a_rule_selected}", flush=True)

    # 3. Build Pilot-300 actual USD arms & calibrate empirical heavy-tail sigma for S1
    p3_usd = _build_pilot300_arms_and_costs()
    log_sd_pilot_usd = float(np.std(np.log(np.maximum(1e-9, p3_usd["recorded_lower"]["k8_usd"]))))
    log_sd_dev_tok = float(np.std(np.log(np.maximum(1.0, full_k8_tok))))
    s1_sigma = max(0.35, float(np.sqrt(max(0.0, log_sd_pilot_usd**2 - log_sd_dev_tok**2))))

    # 4. Build S3 paired 571 p_zs arms
    p571 = load_devmath711_strict(cohorts, wmap_key="p_zs", cohort_names=PAIRED_571_COHORTS)
    if len(p571["paths"]) != 571:
        raise AssertionError(f"Expected 571 paired p_zs problems, got {len(p571['paths'])}")
    ckw571 = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": p571["pids"], "refs": p571["refs"], "needs_audit_policy": "keep_orig"}
    p571_s = evaluate_policy_grid_p0(p571["paths"], p571["scores"], (2, 4, 6, 8), 8, taus_h8, "S", het_tier1_agree=True, **ckw571)
    p571_k2 = evaluate_policy_grid_p0(p571["paths"], p571["scores"], (2, 4, 6, 8), 8, taus_h8, "K2_then_Exact_Stop", het_tier1_agree=True, **ckw571)
    p571_k6 = evaluate_policy_grid_p0(p571["paths"], p571["scores"], (2, 4, 6), 6, taus_h6, "Exact_Stop", het_tier1_agree=True, **ckw571)
    arms_571 = {
        "Stable": p571_s,
        "S_Odd8": evaluate_lossless_odd_certificate_general_p0(
            p571["paths"], p571["scores"], taus_h8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=p571_s, arm_label="S_Odd8", **ckw571
        ),
        "K2_then_Exact8_Odd": evaluate_lossless_odd_certificate_general_p0(
            p571["paths"], p571["scores"], taus_h8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=p571_k2, arm_label="K2_then_Exact8_Odd", **ckw571
        ),
        "K6_Odd": evaluate_lossless_odd_certificate_general_p0(
            p571["paths"], p571["scores"], taus_h6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6),
            odd_checkpoints=(3, 5), base_parent_arm=p571_k6, arm_label="K6_Odd", **ckw571
        ),
    }
    qtexts_711 = load_devmath711_question_texts(pool711)
    gid_to_q = dict(zip(pool711["gids"], qtexts_711, strict=True))
    qtexts_571 = [gid_to_q[g] for g in p571["gids"]]
    x_joint_571 = np.hstack([extract_question_text_feature_matrix(qtexts_571), extract_k4_feature_matrix(p571["paths"], p571["scores"])])
    k8_571 = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in p571["paths"]], dtype=np.float64)
    st4_571 = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:4]) for seq in p571["paths"]], dtype=np.float64)
    arms_571["S_Odd8_Joint_lin_OOF"] = build_strict_oof_k4_learn_arm(
        x_joint_571, p571["gids"], arms_571["S_Odd8"], st4_571, k8_571, alpha=ALPHA, budget_frac=BUDGET_FRAC,
        n_hypotheses=320, n_outer_folds=5, basis="linear", seed=2026571, policy_name="S_Odd8_Joint_lin_OOF"
    )

    # 5. Run 10,000-rep joint power gate across all regimes
    wt = build_bootstrap_weights(N_EVAL, n_boot=N_BOOT, seed=20261214)
    lut_m320 = precompute_max_allowed_errors(N_CAL, ALPHA, 320, delta=LTT_DELTA)
    lut_m80 = precompute_max_allowed_errors(N_CAL, ALPHA, 80, delta=LTT_DELTA)

    regimes: dict[str, dict[str, Any]] = {}
    seed_ctr = 20261215

    def _run_pair(
        pool_arms: Mapping[str, Mapping[str, Any]],
        k8_vec: np.ndarray,
        lut: np.ndarray,
        a_nm: str,
        b_nm: str,
        **kw: Any,
    ) -> dict[str, Any]:
        nonlocal seed_ctr
        seed_ctr += 1
        return run_wp19_joint_power_gate_pair(
            pool_arms[a_nm],
            pool_arms[b_nm],
            k8_vec,
            lut,
            n_cal=N_CAL,
            n_eval=N_EVAL,
            budget_frac=BUDGET_FRAC,
            alpha=ALPHA,
            sim_reps=SIM_REPS,
            sim_chunk=SIM_CHUNK,
            wt=wt,
            seed=seed_ctr,
            **kw,
        )

    s0_raw_pairs: list[tuple[str, str]] = []
    for b_nm in _dedup_keep_order([b_primary_free, "K2_then_Exact8_Odd", "K6_Odd", "F2R3_LTT_per_trace", "NextSample_StreamMarginal_LTT"]):
        s0_raw_pairs.append(("S_Odd8", b_nm))
    for a_nm in _dedup_keep_order([a_rule_selected, "S_Odd8_Joint_lin_OOF"]):
        if a_nm == "S_Odd8":
            continue
        for b_nm in _dedup_keep_order([b_primary_free, b_primary_with_learn, "K2_Exact8_Odd_Joint_lin_OOF", "K6_Odd"]):
            s0_raw_pairs.append((a_nm, b_nm))
    s0_pairs = _dedup_pairs(s0_raw_pairs)

    regimes["S0_nominal_padapt_m320"] = {f"{a}_vs_{b}": _run_pair(arms, full_k8_tok, lut_m320, a, b) for a, b in s0_pairs}
    print("Finished S0 M=320", flush=True)

    s0_m80_pairs = _dedup_pairs([
        (locked_A, locked_B),
        ("S_Odd8", b_primary_free),
        ("S_Odd8", "K6_Odd"),
        (a_rule_selected, b_primary_free),
        ("S_Odd8_Joint_lin_OOF", b_primary_with_learn),
        ("S_Odd8_Joint_lin_OOF", b_primary_free),
    ])
    regimes["S0_nominal_padapt_m80"] = {f"{a}_vs_{b}": _run_pair(arms, full_k8_tok, lut_m80, a, b) for a, b in s0_m80_pairs}

    stress_pairs = _dedup_pairs([
        (locked_A, locked_B),
        ("S_Odd8", b_primary_free),
        (a_rule_selected, b_primary_free),
        ("S_Odd8_Joint_lin_OOF", b_primary_with_learn),
        ("S_Odd8_Joint_lin_OOF", b_primary_free),
        ("S_Odd8", "K6_Odd"),
    ])

    regimes["S1_cost_long_tail_m320"] = {
        f"{a}_vs_{b}": _run_pair(arms, full_k8_tok, lut_m320, a, b, cost_tail_sigma=s1_sigma) for a, b in stress_pairs
    }
    regimes["S2a_attenuation_20pct_m320"] = {
        f"{a}_vs_{b}": _run_pair(arms, full_k8_tok, lut_m320, a, b, cost_attenuation_frac=0.20, c100_win_attenuation_frac=0.20)
        for a, b in stress_pairs
    }
    regimes["S2b_attenuation_35pct_m320"] = {
        f"{a}_vs_{b}": _run_pair(arms, full_k8_tok, lut_m320, a, b, cost_attenuation_frac=0.35, c100_win_attenuation_frac=0.35)
        for a, b in stress_pairs
    }
    print("Finished S1/S2 stress regimes", flush=True)

    regimes["S3_pzs_571_m320"] = {
        f"{a}_vs_{b}": _run_pair(arms_571, k8_571, lut_m320, a, b)
        for a, b in (
            ("S_Odd8", "K2_then_Exact8_Odd"),
            ("S_Odd8", "K6_Odd"),
            ("S_Odd8", "Stable"),
            ("S_Odd8_Joint_lin_OOF", "K2_then_Exact8_Odd"),
        )
    }
    print("Finished S3 p_zs 571 regime", flush=True)

    for bkey, rkey in (("recorded_lower", "S4_pilot300_actual_usd_lower_m320"), ("median_retry_mid", "S4_pilot300_actual_usd_mid_m320")):
        p3a = p3_usd[bkey]["arms"]
        p3k = p3_usd[bkey]["k8_usd"]
        regimes[rkey] = {
            f"{a}_vs_{b}": _run_pair(p3a, p3k, lut_m320, a, b, cost_key="cost")
            for a, b in (("S_Odd8", "K2_then_Exact8_Odd"), ("S_Odd8", "K6_Odd"))
        }
    print("Finished S4 Pilot-300 actual USD regimes", flush=True)

    # 6. Read-only E9 pool inventory audit
    inv = _audit_e9_reserve_inventory()

    # 7. Honest G3 decision gate on single locked equal-information primary pair at S0 M=320 (Issue #87 §4)
    r_locked = regimes["S0_nominal_padapt_m320"][locked_pair_key]
    r_free = regimes["S0_nominal_padapt_m320"][f"S_Odd8_vs_{b_primary_free}"]
    r_rule_vs_free = regimes["S0_nominal_padapt_m320"][f"{a_rule_selected}_vs_{b_primary_free}"]
    r_k6 = regimes["S0_nominal_padapt_m320"]["S_Odd8_vs_K6_Odd"]
    r_jnt_eq = regimes["S0_nominal_padapt_m320"][f"S_Odd8_Joint_lin_OOF_vs_{b_primary_with_learn}"]

    primary_passes = bool(r_locked["g3_primary_power_gate_pass"])
    verdict = "READY_FOR_USER_APPROVAL_TO_LOCK_T5" if primary_passes else "STOP_AT_OFFLINE_STAGE"
    reason_zh = (
        f"依 Issue #87 §4 唯一锁定等息主检验对 `{locked_pair_key}` 在 `S0 M=320` 下："
        f"联合可行率={100*r_locked['p_joint_feasible']:.1f}%、无条件主检验功效={100*r_locked['p_wp19_primary_uncond']:.1f}%"
        f"（Tango>-2pp={100*r_locked['p_tango_noninf_gt_m2']:.1f}%，费用比上界<0.90={100*r_locked['p_ratio_ci95_lt_090']:.1f}%，均值 ρ={r_locked['jf_rho_mean']}）；"
        f"并行诊断对照：`S_Odd8 vs {b_primary_free}` 主功效={100*r_free['p_wp19_primary_uncond']:.1f}%（ρ={r_free['jf_rho_mean']}），"
        f"`{a_rule_selected} vs {b_primary_free}` 主功效={100*r_rule_vs_free['p_wp19_primary_uncond']:.1f}%（ρ={r_rule_vs_free['jf_rho_mean']}），"
        f"`S_Odd8_Joint_lin_OOF vs {b_primary_with_learn}` 主功效={100*r_jnt_eq['p_wp19_primary_uncond']:.1f}%（ρ={r_jnt_eq['jf_rho_mean']}），"
        f"参照 `S_Odd8 vs K6_Odd` 主功效={100*r_k6['p_wp19_primary_uncond']:.1f}%（ρ={r_k6['jf_rho_mean']}）。"
        + ("满足联合可行≥90%与主检验≥80%，可提交用户审批是否锁定 T5。" if primary_passes else "唯一锁定主检验未达到≥80%硬门槛，严格依 Issue #87 §5–§6 停在离线阶段，不启动 T5/Cal/T9 新采集。")
    )

    gate_payload: dict[str, Any] = {
        "schema_version": "wp19_g3_dev_power_gate_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "power_gate.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "certification.py",
            ],
            input_paths={
                "e3_summary": E3_JSON_PATH,
                "e3_oof": E3_NPZ_PATH,
                "pilot300_traces": PILOT_TRACES_PATH,
            },
            config={
                "n_cal": N_CAL,
                "n_eval": N_EVAL,
                "alpha": ALPHA,
                "budget_frac": BUDGET_FRAC,
                "sim_reps": SIM_REPS,
                "n_boot": N_BOOT,
                "locked_primary_pair": locked_pair_key,
            },
            seeds={"g3_base_seed": 20261215, "bootstrap_seed": 20261214, "report_run_seed": 20261221},
        ),
        "design": {
            "n_cal": N_CAL,
            "n_eval": N_EVAL,
            "n_total": N_CAL + N_EVAL,
            "alpha": ALPHA,
            "budget_frac": BUDGET_FRAC,
            "sim_reps": SIM_REPS,
            "n_boot": N_BOOT,
            "vectorized_ltt_parity_verified": True,
        },
        "locked_arms": sel_log["locked_arms"],
        "stress_calibration": {
            "pilot300_k8_usd_lower_log_sd": round(log_sd_pilot_usd, 4),
            "devmath711_k8_tok_log_sd": round(log_sd_dev_tok, 4),
            "s1_sigma_used": round(s1_sigma, 4),
        },
        "regimes": regimes,
        "e9_reserve_inventory": inv,
        "g3_decision": {
            "verdict": verdict,
            "locked_primary_pair": locked_pair_key,
            "locked_primary_pass": primary_passes,
            "free_primary_pass": bool(r_free["g3_primary_power_gate_pass"]),
            "rule_learn_vs_free_diagnostic_pass": bool(r_rule_vs_free["g3_primary_power_gate_pass"]),
            "joint_learn_equal_info_pass": bool(r_jnt_eq["g3_primary_power_gate_pass"]),
            "k6_odd_reference_pass": bool(r_k6["g3_primary_power_gate_pass"]),
            "reason_zh": reason_zh,
        },
    }
    _write_json(OUT_DIR / "g3_dev_power_gate_10k.json", gate_payload)
    _write_prereg_draft_md(sel_log, gate_payload)
    print(f"G3 completed in {gate_payload['elapsed_s']}s -> {OUT_DIR} | verdict={verdict}")


if __name__ == "__main__":
    main()
