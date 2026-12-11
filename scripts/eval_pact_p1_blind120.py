"""P1 Independent Blind Evaluation (BlindOmniCert-120) & Live Online API Wall-Clock Report.

Evaluates locked `CertPACT_Tri248_m1.0` strictly against `preregistration_lock_certified_pact.json`:
  1) P1-1 Offline 50/50 LTT Iso-Cost Frontier vs RISC_Add & RISC_TPCS (K in {2,4,6,8})
  2) P1-1 Zero-Tuning Hard-201 Threshold Transfer
  3) P1-1 Orthogonal 2x2/2x3 Ablation & Exact Algebraic Futility Pruning Zero-Mismatch Audit
  4) P1-2 True Online Wall-Clock Latency Breakdown & Live Online vs Fixed-K4 Baseline
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.wodag_v2.evaluation import pre_canonicalize_records
from scripts.run_pact_p0_frontier import (
    _build_p0_prefix_cache,
    _build_strategy_specs,
    _eval_policy_batch,
    _prepare_strategy_tensors,
    _run_p0_dataset,
)
from scripts.run_pact_stage0_redteam import _fmt_ci
from scripts.run_pact_upgrade_suite import _load_jsonl

P1_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
P1_ABL_ALPHAS: tuple[float, ...] = (0.30, 0.35, 0.40)

P1_DIR = REPO_ROOT / "results" / "pact_p1_blind120"
P0_DIR = REPO_ROOT / "results" / "pact_p0_frontier"
LOCK_PATH = P0_DIR / "preregistration_lock_certified_pact.json"
P0_REPORT_PATH = P0_DIR / "pact_p0_frontier_report.json"


def _load_p1_dataset() -> dict[str, Any]:
    meta_p = P1_DIR / "blind120_meta.jsonl"
    if not meta_p.exists():
        raise FileNotFoundError(f"Missing P1 meta file: {meta_p}")
    meta = _load_jsonl(meta_p)
    pre_canonicalize_records(meta)

    s2b_path = P1_DIR / "scores" / "blind120_stage2b_scores.jsonl"
    live_path = P1_DIR / "scores" / "online_live_s2b_scores.jsonl"
    s2b_rows = _load_jsonl(s2b_path) if s2b_path.exists() else _load_jsonl(live_path)
    s2b = {str(d["trace_key"]): d for d in s2b_rows}

    s0_path = P1_DIR / "scores" / "blind120_stage0_scores.jsonl"
    s0 = {str(d["trace_key"]): d for d in _load_jsonl(s0_path)} if s0_path.exists() else {}

    fam_a: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    fam_b: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta:
        pid = str(r["problem_id"])
        coh = str(r["cohort"])
        if coh == "deepseek":
            fam_a[pid].append(r)
        elif coh in ("qwen3_8", "qwen3.8"):
            fam_b[pid].append(r)

    pids = sorted(pid for pid in fam_a if len(fam_a[pid]) >= 4 and len(fam_b.get(pid, [])) >= 4)
    for pid in pids:
        fam_a[pid].sort(key=lambda x: int(x["sample_idx"]))
        fam_b[pid].sort(key=lambda x: int(x["sample_idx"]))

    wmaps: dict[str, dict[str, float]] = {"p_adapt": {}, "p_zs": {}}
    for r in meta:
        if r.get("skip_prm") or r.get("is_length_truncated"):
            continue
        tk = str(r["trace_key"])
        wmaps["p_adapt"][tk] = float(s2b[tk]["ep1_prob"])
        wmaps["p_zs"][tk] = float(s0[tk]["prm_last"]) if tk in s0 else float(s2b[tk]["ep1_prob"])

    return {
        "kind": "independent",
        "pids": pids,
        "fam_a": fam_a,
        "fam_b": fam_b,
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": wmaps,
    }


def _eval_zero_tuning_transfer(
    cache: dict[str, Any],
    specs: list[dict[str, Any]],
    lock_doc: dict[str, Any],
    *,
    n_perms: int,
) -> dict[str, Any]:
    """Evaluate zero-tuning transfer using exact frozen Hard-201 thresholds from preregistration lock."""
    locked_name = lock_doc["locked_method"]["name"]
    spec_by_name = {sp["name"]: sp for sp in specs}

    # Load RISC Hard-201 mean thresholds from P0 report if available
    p0_tr: dict[str, Any] = {}
    if P0_REPORT_PATH.exists():
        p0_rep = json.loads(P0_REPORT_PATH.read_text(encoding="utf-8"))
        p0_tr = p0_rep.get("hard201_zero_tuning_transfer", {}).get("frozen200", {})

    out: dict[str, Any] = {}
    n_prob = len(cache["pids"])
    pt_lk = _prepare_strategy_tensors(spec_by_name[locked_name], cache)
    pt_ra = _prepare_strategy_tensors(spec_by_name["RISC_Add_K4"], cache)
    pt_rt = _prepare_strategy_tensors(spec_by_name["RISC_TPCS_K4"], cache)

    for ak in ("0.10", "0.12", "0.15", "0.20"):
        if ak not in lock_doc["locked_hard201_thresholds"]:
            continue
        tau_lk = float(lock_doc["locked_hard201_thresholds"][ak]["mean_tau"])
        alpha = float(ak)
        row: dict[str, Any] = {}

        def _eval_tau(pt: dict[str, Any], tau_val: float) -> dict[str, Any]:
            covs, risks, ctrls, toks, lats = [], [], [], [], []
            for d_i in range(n_perms):
                acc, corr, tok, lat, _, _ = _eval_policy_batch(pt, d_i, slice(None), np.asarray([tau_val], dtype=np.float64))
                na = float(np.sum(acc[0]))
                ne = float(np.sum(acc[0] & (~corr[0])))
                r_d = (ne / na) if na > 0 else 0.0
                covs.append(na / max(1, n_prob))
                risks.append(r_d)
                ctrls.append(r_d <= alpha + 1e-12)
                toks.append(float(np.mean(tok[0])))
                if cache["has_lat"]:
                    lats.append(float(np.mean(lat[0])))
            return {
                "tau": tau_val,
                "mean_coverage": round(float(np.mean(covs)), 4),
                "mean_emp_risk": round(float(np.mean(risks)), 5),
                "risk_control_rate": round(float(np.mean(ctrls)), 4),
                "avg_tok": round(float(np.mean(toks)), 1),
                "avg_e2e_lat_s": round(float(np.mean(lats)), 2) if lats else None,
            }

        row[locked_name] = _eval_tau(pt_lk, tau_lk)
        if ak in p0_tr:
            if "RISC_Add_K4" in p0_tr[ak]:
                row["RISC_Add_K4"] = _eval_tau(pt_ra, float(p0_tr[ak]["RISC_Add_K4"]["h201_mean_tau"]))
            if "RISC_TPCS_K4" in p0_tr[ak]:
                row["RISC_TPCS_K4"] = _eval_tau(pt_rt, float(p0_tr[ak]["RISC_TPCS_K4"]["h201_mean_tau"]))
        out[ak] = row
    return out


def _summarize_pool_profile(ds: dict[str, Any], cache: dict[str, Any]) -> dict[str, Any]:
    """Compute overall and difficulty-stratified baseline scaling accuracy/tokens."""
    pids = ds["pids"]
    overall = {
        "n_problems": len(pids),
        "acc_by_k": {f"K{k}": round(float(np.mean(cache[f"corr{k}"])), 4) for k in (2, 4, 6, 8)},
        "avg_tok_by_k": {f"K{k}": round(float(np.mean(cache[f"tok{k}"])), 1) for k in (2, 4, 6, 8)},
    }
    by_band: dict[str, Any] = {}
    sources = sorted({str(ds["fam_a"][p][0]["source"]) for p in pids})
    for src in sources:
        idx = [i for i, p in enumerate(pids) if str(ds["fam_a"][p][0]["source"]) == src]
        by_band[src] = {
            "n_problems": len(idx),
            "acc_by_k": {f"K{k}": round(float(np.mean(cache[f"corr{k}"][:, idx])), 4) for k in (2, 4, 6, 8)},
            "avg_tok_by_k": {f"K{k}": round(float(np.mean(cache[f"tok{k}"][:, idx])), 1) for k in (2, 4, 6, 8)},
        }
    return {"overall": overall, "by_band": by_band}


def _summarize_online_runs(ds: dict[str, Any] | None = None, cache: dict[str, Any] | None = None) -> dict[str, Any]:
    """Summarize real live wall-clock online-pact vs online-fixedk4 logs (+ offline latency cross-check)."""
    pact_p = P1_DIR / "online_pact_runs.jsonl"
    fk4_p = P1_DIR / "online_fixedk4_runs.jsonl"
    out: dict[str, Any] = {"has_online_pact": pact_p.exists(), "has_online_fixedk4": fk4_p.exists()}
    pid_to_idx = {p: i for i, p in enumerate(ds["pids"])} if ds is not None else {}

    if pact_p.exists():
        rows = _load_jsonl(pact_p)
        by_pid = {str(r["problem_id"]): r for r in rows}
        rlist = list(by_pid.values())
        reasons = collections.Counter(str(r["exit_reason"]) for r in rlist)
        n_acc = sum(1 for r in rlist if r.get("accepted"))
        n_err = sum(1 for r in rlist if r.get("accepted") and not r.get("correct"))
        wall = np.asarray([float(r["wall_total_s"]) for r in rlist], dtype=np.float64)
        gen_s = np.asarray(
            [float(r["t1_gen_s"]) + float(r["t2_gen_s"]) + float(r["t3_gen_s"]) for r in rlist], dtype=np.float64
        )
        prm_http = np.asarray(
            [float(r["t1_prm_http_s"]) + float(r["t2_prm_http_s"]) + float(r["t3_prm_http_s"]) for r in rlist],
            dtype=np.float64,
        )
        prm_gpu = np.asarray([float(r["prm_gpu_ms_sum"]) / 1000.0 for r in rlist], dtype=np.float64)
        toks = np.asarray([float(r["total_tokens"]) for r in rlist], dtype=np.float64)
        by_src_sum: dict[str, Any] = {}
        for src in sorted({str(r["source"]) for r in rlist}):
            sub = [r for r in rlist if str(r["source"]) == src]
            sa = sum(1 for r in sub if r.get("accepted"))
            sc = sum(1 for r in sub if r.get("accepted") and r.get("correct"))
            by_src_sum[src] = {
                "n": len(sub),
                "accepted": sa,
                "correct_given_accept": sc,
                "emp_risk": round(1.0 - (sc / max(1, sa)), 4) if sa > 0 else 0.0,
                "avg_k": round(float(np.mean([float(r["k_used"]) for r in sub])), 2),
                "avg_tok": round(float(np.mean([float(r["total_tokens"]) for r in sub])), 1),
                "wall_mean_s": round(float(np.mean([float(r["wall_total_s"]) for r in sub])), 2),
                "exit_reasons": dict(collections.Counter(str(r["exit_reason"]) for r in sub)),
            }

        out["online_pact"] = {
            "n_problems": len(rlist),
            "exit_reasons": dict(reasons),
            "by_band": by_src_sum,
            "emp_coverage": round(n_acc / max(1, len(rlist)), 4),
            "emp_risk_given_accept": round(n_err / max(1, n_acc), 4),
            "avg_tokens": round(float(np.mean(toks)), 1),
            "avg_k_used": round(float(np.mean([float(r["k_used"]) for r in rlist])), 3),
            "wall_total_mean_s": round(float(np.mean(wall)), 2),
            "wall_total_p50_s": round(float(np.percentile(wall, 50)), 2),
            "wall_total_p95_s": round(float(np.percentile(wall, 95)), 2),
            "gen_wall_mean_s": round(float(np.mean(gen_s)), 2),
            "prm_http_mean_s": round(float(np.mean(prm_http)), 3),
            "prm_gpu_mean_s": round(float(np.mean(prm_gpu)), 3),
            "http_network_overhead_mean_s": round(float(np.mean(np.maximum(0.0, prm_http - prm_gpu))), 3),
            "mean_retries": round(float(np.mean([float(r.get("retries", 0)) for r in rlist])), 3),
        }

        if fk4_p.exists():
            frows = list({str(r["problem_id"]): r for r in _load_jsonl(fk4_p)}.values())
            common = [str(r["problem_id"]) for r in frows if str(r["problem_id"]) in by_pid]
            if common:
                fmap = {str(r["problem_id"]): r for r in frows}
                p_sub = [by_pid[pid] for pid in common]
                f_sub = [fmap[pid] for pid in common]
                offline_par4_s = None
                if cache is not None and pid_to_idx:
                    c_idx = [pid_to_idx[pid] for pid in common if pid in pid_to_idx]
                    if c_idx:
                        offline_par4_s = round(float(np.mean(cache["lat_par4"][:, c_idx])), 2)
                out["matched_online_vs_fixedk4"] = {
                    "n_common": len(common),
                    "pact_wall_mean_s": round(float(np.mean([r["wall_total_s"] for r in p_sub])), 2),
                    "fixedk4_wall_mean_s": round(float(np.mean([r["wall_total_s"] for r in f_sub])), 2),
                    "offline_reconstructed_k4_par_lat_s": offline_par4_s,
                    "pact_tok_mean": round(float(np.mean([r["total_tokens"] for r in p_sub])), 1),
                    "fixedk4_tok_mean": round(float(np.mean([r["total_tokens"] for r in f_sub])), 1),
                    "pact_acc_cov": round(sum(1 for r in p_sub if r["accepted"]) / len(common), 4),
                    "pact_acc_corr": round(sum(1 for r in p_sub if r["accepted"] and r["correct"]) / max(1, sum(1 for r in p_sub if r["accepted"])), 4),
                    "fixedk4_acc": round(sum(1 for r in f_sub if r["correct"]) / len(common), 4),
                }
    return out


def _render_markdown(report: dict[str, Any]) -> str:
    locked = report["locked_method_name"]
    ds_res = report["p1_1_blind_eval"]
    pp = report["pool_profile"]
    ov = pp["overall"]
    lines: list[str] = [
        "# P1 独立盲测（BlindOmniCert-120）与真实在线 API 闭环报告",
        "",
        f"- **冻结方法**：`{locked}`（严格按 P0 锁定协议 `preregistration_lock_certified_pact.json` 评测）",
        f"- **评测规模**：`n_problems={ds_res['n_problems']}`, `n_perms={report['n_perms']}`, `n_boot={report['n_boot']}`, 耗时 `{report['elapsed_s']}s`",
        "",
        "## 0. BlindOmniCert-120 基础难度谱与缩放特征（K=2 / 4 / 6 / 8）",
        "",
        "| 分组 | 题数 | `K=2` Acc (Tok) | `K=4` Acc (Tok) | `K=6` Acc (Tok) | `K=8` Acc (Tok) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **Overall** | {ov['n_problems']} | {ov['acc_by_k']['K2']*100:.2f}% ({ov['avg_tok_by_k']['K2']:,.0f}) | {ov['acc_by_k']['K4']*100:.2f}% ({ov['avg_tok_by_k']['K4']:,.0f}) | {ov['acc_by_k']['K6']*100:.2f}% ({ov['avg_tok_by_k']['K6']:,.0f}) | {ov['acc_by_k']['K8']*100:.2f}% ({ov['avg_tok_by_k']['K8']:,.0f}) |",
    ]
    for bname, bstat in pp["by_band"].items():
        lines.append(
            f"| `{bname}` | {bstat['n_problems']} | {bstat['acc_by_k']['K2']*100:.2f}% ({bstat['avg_tok_by_k']['K2']:,.0f}) | {bstat['acc_by_k']['K4']*100:.2f}% ({bstat['avg_tok_by_k']['K4']:,.0f}) | {bstat['acc_by_k']['K6']*100:.2f}% ({bstat['avg_tok_by_k']['K6']:,.0f}) | {bstat['acc_by_k']['K8']*100:.2f}% ({bstat['avg_tok_by_k']['K8']:,.0f}) |"
        )

    lines.extend(
        [
            "",
            "## 1. P1-1 独立盲测 50/50 LTT 等风险 × 等成本前沿（含预注册档与超难集活跃档）",
            "",
            f"| α | `{locked}` Cov (Risk/Ctrl/Tok/Lat) | 剪枝省Tok | `RISC_Add` 同预算 Cov | **ΔIsoCost vs RISC_Add (95% CI, p)** | `RISC_TPCS` 同预算 Cov | **ΔIsoCost vs RISC_TPCS (95% CI, p)** |",
            "| :---: | :--- | :---: | :--- | :---: | :--- | :---: |",
        ]
    )
    for ak in ("0.10", "0.15", "0.20", "0.25", "0.30", "0.35", "0.40"):
        blk = ds_res["by_alpha"][ak]
        st = blk["strategies"][locked]
        ic = blk["iso_comparisons"][locked]
        unp_tok = blk["strategies"]["CertPACT_248_m1.0"]["avg_tok"]
        da = ic["vs_risc_add_hull"]["delta_coverage"]
        dt = ic["vs_risc_tpcs_hull"]["delta_coverage"]
        lat_s = "—" if st["avg_e2e_lat_s"] is None else f"{st['avg_e2e_lat_s']:.1f}s"
        lines.append(
            f"| {ak} | {st['mean_coverage']*100:.1f}% ({st['mean_emp_risk']*100:.1f}%/{st['risk_control_rate']*100:.0f}%/{st['avg_tok']:,.0f}/{lat_s}) "
            f"| {st['avg_tok'] - unp_tok:+,.0f} "
            f"| {ic['vs_risc_add_hull']['ref_cov']*100:.1f}% ({ic['vs_risc_add_hull']['ref_bracket']}) "
            f"| **{da['diff_B_minus_A']*100:+.2f}pp** ([{da['ci_low']*100:+.2f}, {da['ci_high']*100:+.2f}], {da['p_value_display']}) "
            f"| {ic['vs_risc_tpcs_hull']['ref_cov']*100:.1f}% ({ic['vs_risc_tpcs_hull']['ref_bracket']}) "
            f"| **{dt['diff_B_minus_A']*100:+.2f}pp** ([{dt['ci_low']*100:+.2f}, {dt['ci_high']*100:+.2f}], {dt['p_value_display']}) |"
        )

    pa = ds_res["pruning_exactness_audit"]["CertPACT_Tri248Strict_m1.0"]
    pc = ds_res["pruning_exactness_audit"]["CertPACT_Tri248_m1.0"]
    lines.extend(
        [
            "",
            f"- **精确代数无用剪枝失配率**：`Tri248_m1.0 = {pc['violation_rate']*100:.4f}% (n={pc['acc_mask_mismatch_count']})`, `Tri248Strict_m1.0 = {pa['violation_rate']*100:.4f}% (n={pa['acc_mask_mismatch_count']})`",
            "",
            "## 2. P1-1 正交 2×2 / 2×3 消融与 DiD 交互效应检验（活跃区间 α = 0.30 / 0.35 / 0.40）",
            "",
            "| α | `FixedK4` (m=0 / m=1.0) | `Decoupled` (m=0 / m=1.0) | `Coupled_248` (m=0 / m=1.0) | `Tri248_m1.0` (Cov/Tok) | DiD交互 `(Coupled - Decoupled)` (95% CI, p) | `CertRISCAdd_m1.0` (Cov/Tok) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ak in ("0.30", "0.35", "0.40"):
        blk = ds_res["by_alpha"][ak]
        s = blk["strategies"]
        did = blk["ablation_did_tests"]["m1.0"]["did_coupled_vs_decoupled_cov"]
        lines.append(
            f"| {ak} "
            f"| {s['RISC_TPCS_K4']['mean_coverage']*100:.1f}% / {s['RISC_TPCS_K4_m1.0']['mean_coverage']*100:.1f}% "
            f"| {s['Decoupled_PACT_m0.0']['mean_coverage']*100:.1f}% / {s['Decoupled_PACT_m1.0']['mean_coverage']*100:.1f}% "
            f"| {s['CertPACT_248_m0.0']['mean_coverage']*100:.1f}% / {s['CertPACT_248_m1.0']['mean_coverage']*100:.1f}% "
            f"| {s['CertPACT_Tri248_m1.0']['mean_coverage']*100:.1f}% ({s['CertPACT_Tri248_m1.0']['avg_tok']:,.0f}) "
            f"| **{did['diff_B_minus_A']*100:+.2f}pp** ([{did['ci_low']*100:+.2f}, {did['ci_high']*100:+.2f}], {did['p_value_display']}) "
            f"| {s['CertRISCAdd_248_m1.0']['mean_coverage']*100:.1f}% ({s['CertRISCAdd_248_m1.0']['avg_tok']:,.0f}) |"
        )

    lines.extend(
        [
            "",
            "## 3. Hard-201 零调参迁移验证（Direct Lock Application）",
            "",
            "| α | `CertPACT_Tri248_m1.0` Cov / Risk / Ctrl / Tok (τ) | `RISC_Add_K4` Cov / Risk / Ctrl | `RISC_TPCS_K4` Cov / Risk / Ctrl |",
            "| :---: | :--- | :--- | :--- |",
        ]
    )
    for ak, row in report["zero_tuning_transfer"].items():
        lk = row[locked]
        ra = row.get("RISC_Add_K4")
        rt = row.get("RISC_TPCS_K4")
        ra_s = f"{ra['mean_coverage']*100:.1f}% / {ra['mean_emp_risk']*100:.2f}% / {ra['risk_control_rate']*100:.0f}%" if ra else "—"
        rt_s = f"{rt['mean_coverage']*100:.1f}% / {rt['mean_emp_risk']*100:.2f}% / {rt['risk_control_rate']*100:.0f}%" if rt else "—"
        lines.append(
            f"| {ak} | {lk['mean_coverage']*100:.1f}% / {lk['mean_emp_risk']*100:.2f}% / {lk['risk_control_rate']*100:.0f}% / {lk['avg_tok']:,.0f} (`{lk['tau']:.3f}`) | {ra_s} | {rt_s} |"
        )

    onl = report["online_execution"]
    if onl.get("online_pact"):
        op = onl["online_pact"]
        lines.extend(
            [
                "",
                "## 4. P1-2 真实在线 API + Colab L4 PRM 闭环实测报告",
                "",
                f"- 题目数：`{op['n_problems']}`，退出分支分布：`{op['exit_reasons']}`",
                f"- 真实经验覆盖率 / 风险 / 平均K / Token：`{op['emp_coverage']*100:.1f}%` / `{op['emp_risk_given_accept']*100:.2f}%` / `K={op['avg_k_used']:.2f}` / `{op['avg_tokens']:,.0f}` tok",
                f"- 真实端到端墙钟：`mean={op['wall_total_mean_s']}s`, `p50={op['wall_total_p50_s']}s`, `p95={op['wall_total_p95_s']}s`（其中 API生成 `{op['gen_wall_mean_s']}s`, PRM HTTP `{op['prm_http_mean_s']}s`, PRM GPU纯计算 `{op['prm_gpu_mean_s']}s`, 网络往返开销 `{op['http_network_overhead_mean_s']}s`, 平均重试 `{op['mean_retries']}` 次）",
            ]
        )
        if onl.get("matched_online_vs_fixedk4"):
            m = onl["matched_online_vs_fixedk4"]
            lines.append(
                f"- 同题真实在线对照（`n={m['n_common']}`）：`CertPACT` 墙钟 `{m['pact_wall_mean_s']}s` (`{m['pact_tok_mean']:,.0f}` tok, 覆盖 `{m['pact_acc_cov']*100:.1f}%` / 正确 `{m['pact_acc_corr']*100:.1f}%`) vs 在线 `Fixed-K4` 墙钟 `{m['fixedk4_wall_mean_s']}s` (`{m['fixedk4_tok_mean']:,.0f}` tok, 准确率 `{m['fixedk4_acc']*100:.1f}%`；同批题离线重建 K4 并行关键路径估计为 `{m.get('offline_reconstructed_k4_par_lat_s')}s`)"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate P1 BlindOmniCert-120 & Live Online API Runs.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    lock_doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    ds = _load_p1_dataset()
    specs = _build_strategy_specs()
    cache = _build_p0_prefix_cache(ds, n_perms=args.n_perms, seed=args.seed)
    res = _run_p0_dataset(
        "BlindOmniCert-120",
        cache,
        specs,
        n_perms=args.n_perms,
        n_boot=args.n_boot,
        seed=args.seed,
        alphas=P1_ALPHAS,
        abl_alphas=P1_ABL_ALPHAS,
    )
    res.pop("_h201_full_thrs", None)

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "locked_method_name": lock_doc["locked_method"]["name"],
        "pool_profile": _summarize_pool_profile(ds, cache),
        "p1_1_blind_eval": res,
        "zero_tuning_transfer": _eval_zero_tuning_transfer(cache, specs, lock_doc, n_perms=args.n_perms),
        "online_execution": _summarize_online_runs(ds=ds, cache=cache),
    }
    (P1_DIR / "pact_p1_blind120_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (P1_DIR / "PACT_P1_BLIND120_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[p1-eval] COMPLETE in {report['elapsed_s']}s -> {P1_DIR / 'PACT_P1_BLIND120_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
