"""WP19 E8: DevMath-711 LOSO Worst-Group Audit & Strict P0 Verification of WP17 Historical Cohorts + Pilot-300 USD.

Strictly offline (0 API / 0 GPU) and strictly read-only on:
  - ``results/track2-frozen200/``
  - ``results/pact_wp18/pilot300/``
  - ``results/pact_wp17/``

Excludes Open_MultiHop_QA_Hotpot & Science_MCQ_MMLU_Pro from the main mathematical pool.
Loads all WP17 historical queues via P0 strict ``load_raw_score_rows`` + ``assemble_trace_paths``
and verifies 0 mismatches for lossless odd-layer stopping across H=8, 16, and 32.

Outputs under ``results/pact_wp19/e8_historical_check/``:
  - ``e8_historical_check.json``
  - ``E8_HISTORICAL_CHECK_REPORT.md``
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

from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_eval import STAGE2_DATA_DIR, STAGE2_TRACES_DIR
from scripts.run_wp18_18_0_grading_audit import (
    _build_graded_seq,
    _grade_seq_traces,
    _load_full_ref_map,
)
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import (
    _build_devmath_prob_and_trace_rows,
    _load_pilot300_bundle,
    _write_json,
)
from scripts.run_wp18_issue85_p1_dev import DEVMATH_COHORTS, load_devmath711_strict
from scripts.run_wp18_pilot300_eval import TRACES_PATH as PILOT_TRACES_PATH
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl
from sharppar.parallel import (
    LTT_DELTA,
    assemble_trace_paths,
    build_fixed40_grid,
    calibrate_ltt_arm_p0,
    compute_missing_retry_bounds,
    evaluate_f2r_p0,
    evaluate_policy_grid_p0,
    load_raw_score_rows,
)
from sharppar.parallel.certification import build_provenance_manifest
from sharppar.parallel.stopping_theory import evaluate_lossless_odd_certificate_general_p0

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "e8_historical_check"
E3_NPZ_PATH = REPO_ROOT / "results" / "pact_wp19" / "e3_learn_nofeatures" / "e3_oof_frozen_arms.npz"
ALPHA = 0.15
BUDGET_FRAC = 0.65


def _eval_cohort_suite(
    label: str,
    paths: Sequence[Sequence[dict[str, Any]]],
    scores: Sequence[Sequence[float]],
    gids: Sequence[str],
    pids: Sequence[str],
    refs: Sequence[str | None],
    *,
    horizon: int = 8,
    het_tier1_agree: bool = True,
    n_hypotheses: int = 320,
    trace_cost_fn: Any = None,
) -> dict[str, Any]:
    """Evaluate P, Odd8, S, S_Odd8, K6, K6_Odd, K2_then_Exact8, K2_then_Exact8_Odd, F2R3 on one queue."""
    evens = tuple(range(2, horizon + 1, 2))
    odds = tuple(range(3, horizon, 2))
    taus = build_fixed40_grid(horizon, 1.0)
    common = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
        "trace_cost_fn": trace_cost_fn,
    }

    arm_p = evaluate_policy_grid_p0(paths, scores, evens, horizon, taus, "P", het_tier1_agree=het_tier1_agree, **common)
    arm_s = evaluate_policy_grid_p0(paths, scores, evens, horizon, taus, "S", het_tier1_agree=het_tier1_agree, **common)
    arm_k2 = evaluate_policy_grid_p0(paths, scores, evens, horizon, taus, "K2_then_Exact_Stop", het_tier1_agree=het_tier1_agree, **common)
    arms: dict[str, dict[str, Any]] = {
        "P": arm_p,
        f"Odd{horizon}": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus, parent_policy_name="P", horizon=horizon, even_checkpoints=evens, odd_checkpoints=odds,
            het_tier1_agree=het_tier1_agree, base_parent_arm=arm_p, arm_label=f"Odd{horizon}", **common
        ),
        "Stable": arm_s,
        f"S_Odd{horizon}": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus, parent_policy_name="S", horizon=horizon, even_checkpoints=evens, odd_checkpoints=odds,
            het_tier1_agree=het_tier1_agree, base_parent_arm=arm_s, arm_label=f"S_Odd{horizon}", **common
        ),
        "K2_then_Exact": arm_k2,
        f"K2_then_Exact{horizon}_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus, parent_policy_name="K2_then_Exact_Stop", horizon=horizon, even_checkpoints=evens, odd_checkpoints=odds,
            het_tier1_agree=het_tier1_agree, base_parent_arm=arm_k2, arm_label=f"K2_then_Exact{horizon}_Odd", **common
        ),
        "F2R3_per_trace": evaluate_f2r_p0(paths, gids, scores, taus, m_repeat=3, horizon=horizon, batch_size=1, **common),
    }
    if horizon >= 6:
        taus6 = build_fixed40_grid(6, 1.0)
        arm_k6 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6), 6, taus6, "Exact_Stop", het_tier1_agree=het_tier1_agree, **common)
        arms["K6"] = arm_k6
        arms["K6_Odd"] = evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6), odd_checkpoints=(3, 5),
            het_tier1_agree=het_tier1_agree, base_parent_arm=arm_k6, arm_label="K6_Odd", **common
        )

    full_cost_vec = (
        np.asarray([sum(float(trace_cost_fn(t)) for t in seq[:horizon]) for seq in paths], dtype=np.float64)
        if trace_cost_fn is not None
        else np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:horizon]) for seq in paths], dtype=np.float64)
    )
    ck = "cost" if trace_cost_fn is not None else "tok"
    splits = [_make_group_split_positions(gids, s) for s in range(20)]

    lossless_mismatches = {
        nm: int(a["integrity"]["output_mismatches"])
        for nm, a in arms.items()
        if "integrity" in a
    }
    if any(v != 0 for v in lossless_mismatches.values()):
        raise AssertionError(f"{label} lossless mismatch: {lossless_mismatches}")

    res_arms: dict[str, Any] = {}
    for nm, arm in arms.items():
        acc, corr, cmat = arm["acc"], arm["corr"], np.asarray(arm[ck], dtype=np.float64)
        feas_c, fs_c, fs_cost, c_cost, risks = [], [], [], [], []
        n_cal_cert = n_pos_cov = n_ev_bud = n_ev_risk = n_all_pass = 0
        fs_c_all = []
        for ci, ei in splits:
            b_cal = BUDGET_FRAC * float(np.mean(full_cost_vec[ci]))
            b_eval = BUDGET_FRAC * float(np.mean(full_cost_vec[ei]))
            ev = calibrate_ltt_arm_p0(
                acc[:, ci], corr[:, ci], cmat[:, ci],
                acc[:, ei], corr[:, ei], cmat[:, ei],
                (ALPHA,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True
            )[ALPHA]
            m_ev = float(ev["mean_tok"])
            cal_ok = bool(ev["certified"])
            pos_cov = bool(cal_ok and ev["n_acc"] > 0)
            bud_ok = bool(pos_cov and m_ev <= b_eval + 1e-9)
            rsk_val = float(ev["conditional_risk"]) if (pos_cov and ev["conditional_risk"] is not None) else None
            rsk_ok = bool(rsk_val is not None and rsk_val <= ALPHA + 1e-12)
            all_ok = bool(bud_ok and rsk_ok)

            if cal_ok:
                n_cal_cert += 1
            if pos_cov:
                n_pos_cov += 1
            if bud_ok:
                n_ev_bud += 1
            if rsk_ok:
                n_ev_risk += 1
            if all_ok:
                n_all_pass += 1

            ok = bud_ok
            fs_c.append(float(ev["correct_per_100"]) if ok else 0.0)
            fs_c_all.append(float(ev["correct_per_100"]) if all_ok else 0.0)
            fs_cost.append(m_ev if ev["certified"] else 0.0)
            if ok:
                feas_c.append(float(ev["correct_per_100"]))
                c_cost.append(m_ev)
                if rsk_val is not None:
                    risks.append(100.0 * rsk_val)
        res_arms[nm] = {
            "n_feasible": len(feas_c),
            "n_cal_certified": n_cal_cert,
            "n_positive_coverage": n_pos_cov,
            "n_eval_budget_ok": n_ev_bud,
            "n_eval_risk_ok": n_ev_risk,
            "n_all_conditions_pass": n_all_pass,
            "full_c100": round(float(np.mean(fs_c)), 3),
            "all_conditions_full_c100": round(float(np.mean(fs_c_all)), 3),
            "cond_c100": round(float(np.mean(feas_c)), 3) if feas_c else None,
            "cond_risk_pct": round(float(np.mean(risks)), 2) if risks else None,
            "full_mean_cost": round(float(np.mean(fs_cost)), 5 if ck == "cost" else 1),
            "cond_mean_cost": round(float(np.mean(c_cost)), 5 if ck == "cost" else 1) if c_cost else None,
            "mean_frac_of_full_h": round(float(np.mean(c_cost)) / max(1e-12, float(np.mean(full_cost_vec))), 4) if c_cost else None,
        }
    return {
        "label": label,
        "n_problems": len(paths),
        "horizon": horizon,
        "het_tier1_agree": het_tier1_agree,
        "n_hypotheses": n_hypotheses,
        "cost_unit": ck,
        "lossless_mismatches": lossless_mismatches,
        "arms": res_arms,
    }


def _load_stage2_queue_strict(
    ds_name: str,
    score_fname: str,
    *,
    k_max: int = 8,
    het_interleave: bool = True,
    prob_subset: set[str] | None = None,
    extra_trace_path: Path | None = None,
    extra_score_path: Path | None = None,
) -> dict[str, Any]:
    """Load WP17 Stage 2 queue via P0 strict integrity loader & assembler (zero 0.5 backfill)."""
    manifest = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))
    d_info = manifest["datasets"][ds_name]

    def _resolve(raw: str | Path) -> Path:
        cand = Path(raw)
        if cand.exists():
            return cand
        norm = str(raw).replace("\\", "/")
        marker = "/results/"
        if marker in norm:
            relocated = REPO_ROOT / ("results/" + norm.split(marker, 1)[1])
            if relocated.exists():
                return relocated
        return cand

    p_rows = load_jsonl(_resolve(d_info["problems_path"]))
    k_rows = {
        str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "")
        for r in load_jsonl(_resolve(d_info["answer_key_path"]))
    }
    trs = load_jsonl(STAGE2_TRACES_DIR / ds_name / "traces_k8.jsonl")
    sc_rows = load_jsonl(STAGE2_TRACES_DIR / ds_name / score_fname)

    if extra_trace_path is not None and extra_score_path is not None:
        trs = [*trs, *load_jsonl(extra_trace_path)]
        sc_rows = [*sc_rows, *load_jsonl(extra_score_path)]

    allow_extra = prob_subset is not None
    if prob_subset is not None:
        p_rows = [r for r in p_rows if str(r["problem_id"]) in prob_subset]
        trs = [r for r in trs if str(r["problem_id"]) in prob_subset]

    raw_s_map, skip_k, pre_v = load_raw_score_rows(sc_rows)
    bun = assemble_trace_paths(
        p_rows,
        trs,
        raw_s_map,
        k_max=k_max,
        mode="strict",
        het_interleave=het_interleave,
        allow_extra_score_keys=allow_extra,
        pre_violations=pre_v,
        skipped_score_keys=skip_k,
    )
    paths: list[list[dict[str, Any]]] = []
    scores: list[list[float]] = []
    refs: list[str | None] = []
    for pid, seq in zip(bun.pids, bun.paths, strict=True):
        ref = k_rows.get(str(pid)) or seq[0].get("reference_answer")
        hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
        gseq = _build_graded_seq(seq, hits)
        paths.append(gseq)
        scores.append([float(t["ep1_prob"]) for t in gseq])
        refs.append(ref)
    return {
        "pids": list(bun.pids),
        "gids": list(bun.gids),
        "paths": paths,
        "scores": scores,
        "refs": refs,
        "integrity": dict(bun.stats),
    }


def _devmath711_loso_worst_group(pool711: Mapping[str, Any]) -> dict[str, Any]:
    """Compute per-source LOSO and worst-group statistics at M=320 & M=80."""
    paths, scores, gids, srcs, pids, refs = (
        pool711["paths"], pool711["scores"], pool711["gids"], pool711["srcs"], pool711["pids"], pool711["refs"]
    )
    taus8 = build_fixed40_grid(8, 1.0)
    taus6 = build_fixed40_grid(6, 1.0)
    kw = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}
    arm_p = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "P", **kw)
    arm_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "S", **kw)
    arm_k6 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6), 6, taus6, "Exact_Stop", **kw)
    arm_k2 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus8, "K2_then_Exact_Stop", **kw)
    arms = {
        "P": arm_p,
        "Odd8": evaluate_lossless_odd_certificate_general_p0(paths, scores, taus8, parent_policy_name="P", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7), base_parent_arm=arm_p, arm_label="Odd8", **kw),
        "Stable": arm_s,
        "S_Odd8": evaluate_lossless_odd_certificate_general_p0(paths, scores, taus8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7), base_parent_arm=arm_s, arm_label="S_Odd8", **kw),
        "K6": arm_k6,
        "K6_Odd": evaluate_lossless_odd_certificate_general_p0(paths, scores, taus6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6), odd_checkpoints=(3, 5), base_parent_arm=arm_k6, arm_label="K6_Odd", **kw),
        "K2_then_Exact8": arm_k2,
        "K2_then_Exact8_Odd": evaluate_lossless_odd_certificate_general_p0(paths, scores, taus8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7), base_parent_arm=arm_k2, arm_label="K2_then_Exact8_Odd", **kw),
        "F2R3_LTT_per_trace": evaluate_f2r_p0(paths, gids, scores, taus8, m_repeat=3, horizon=8, batch_size=1, **kw),
    }
    npz = np.load(E3_NPZ_PATH)
    for k in ("S_Odd8_Q_lin", "S_Odd8_Prefix_lin", "S_Odd8_Joint_lin"):
        arms[f"{k}_OOF"] = {"acc": npz[f"{k}__acc"], "corr": npz[f"{k}__corr"], "tok": npz[f"{k}__tok"]}

    k8 = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    out = {}
    for m_hyp in (80, 320):
        arm_tbl = {}
        for nm, a in arms.items():
            per_src = {}
            fails = []
            for h in DEVMATH_COHORTS:
                ei = np.asarray([i for i, s in enumerate(srcs) if s == h], dtype=np.int64)
                ci = np.asarray([i for i, s in enumerate(srcs) if s != h], dtype=np.int64)
                b_cal = BUDGET_FRAC * float(np.mean(k8[ci]))
                b_eval = BUDGET_FRAC * float(np.mean(k8[ei]))
                ev = calibrate_ltt_arm_p0(
                    a["acc"][:, ci], a["corr"][:, ci], a["tok"][:, ci],
                    a["acc"][:, ei], a["corr"][:, ei], a["tok"][:, ei],
                    (ALPHA,), n_hypotheses=m_hyp, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True
                )[ALPHA]
                mt = float(ev["mean_tok"])
                cal_cert = bool(ev["certified"])
                pos_cov = bool(cal_cert and ev["n_acc"] > 0)
                ev_bud_ok = bool(pos_cov and mt <= b_eval + 1e-6)
                rsk = (100.0 * float(ev["conditional_risk"])) if (pos_cov and ev["conditional_risk"] is not None) else None
                ev_rsk_ok = bool(rsk is not None and rsk <= 100.0 * ALPHA + 1e-9)
                all_pass = bool(ev_bud_ok and ev_rsk_ok)

                feas = ev_bud_ok
                c100 = float(ev["correct_per_100"]) if feas else 0.0
                c100_all = float(ev["correct_per_100"]) if all_pass else 0.0
                per_src[h] = {
                    "feasible": feas,
                    "cal_certified": cal_cert,
                    "positive_coverage": pos_cov,
                    "eval_budget_ok": ev_bud_ok,
                    "eval_risk_ok": ev_rsk_ok,
                    "all_conditions_pass": all_pass,
                    "c100": round(c100, 2),
                    "all_conditions_c100": round(c100_all, 2),
                    "risk_pct": round(rsk, 2) if rsk is not None else None,
                    "mean_tok": round(mt, 0),
                }
                if not feas:
                    if not cal_cert:
                        fails.append(f"{h}:cal_infeas")
                    elif not pos_cov:
                        fails.append(f"{h}:zero_coverage")
                    else:
                        fails.append(f"{h}:eval_over_budget")
                if not all_pass:
                    if not cal_cert or not pos_cov or not ev_bud_ok:
                        pass
                    elif not ev_rsk_ok:
                        fails.append(f"{h}:eval_risk_gt_alpha")
            arm_tbl[nm] = {
                "n_feasible": sum(1 for v in per_src.values() if v["feasible"]),
                "n_cal_certified": sum(1 for v in per_src.values() if v["cal_certified"]),
                "n_positive_coverage": sum(1 for v in per_src.values() if v["positive_coverage"]),
                "n_eval_budget_ok": sum(1 for v in per_src.values() if v["eval_budget_ok"]),
                "n_eval_risk_ok": sum(1 for v in per_src.values() if v["eval_risk_ok"]),
                "n_all_conditions_pass": sum(1 for v in per_src.values() if v["all_conditions_pass"]),
                "mean_full_c100": round(float(np.mean([v["c100"] for v in per_src.values()])), 2),
                "all_conditions_mean_full_c100": round(float(np.mean([v["all_conditions_c100"] for v in per_src.values()])), 2),
                "worst_group_c100": round(float(min(v["c100"] for v in per_src.values())), 2),
                "all_conditions_worst_group_c100": round(float(min(v["all_conditions_c100"] for v in per_src.values())), 2),
                "max_risk_pct": max((v["risk_pct"] for v in per_src.values() if v["risk_pct"] is not None), default=None),
                "failures": fails,
                "per_source": per_src,
            }
        out[f"m{m_hyp}"] = arm_tbl
    return out


def _write_e8_md(payload: dict[str, Any]) -> None:
    lines = [
        "# WP19 E8：DevMath 留源最差组、WP17 历史队列与 Pilot-300 实际美元复核报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "- **重要方法论纪律**：已严格排除 `Open_MultiHop_QA_Hotpot` 与 `Science_MCQ_MMLU_Pro` 于数学主样本之外；所有 WP17 队列经 P0 严格装载器重装、**0.5 回填禁用**、全量验证无损奇数停机 **0 失配**；跨不同题池的模型差异**不作**因果效应解释。",
        "",
        "## 一、DevMath-711 留一题源（LOSO）逐源与最差组",
    ]
    for m_key, m_label in (("m320", "M=320"), ("m80", "M=80")):
        lines.extend([
            "",
            f"### DevMath-711 留一题源（LOSO, `{m_label}`）逐源与最差组",
            "",
            "| 策略臂 | 校准认证 (/6) | 正覆盖 (/6) | Eval预算通过(旧口径 /6) | Eval风险<=15% (/6) | 全条件通过 (/6) | 均值 `C100` (旧/全) | 最差组 `C100` | 最高已答风险(%) | 失败项 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for nm, r in payload["devmath711_loso"][m_key].items():
            mrsk = f"{r['max_risk_pct']:.2f}" if r["max_risk_pct"] is not None else "NA"
            lines.append(
                f"| `{nm}` | {r['n_cal_certified']}/6 | {r['n_positive_coverage']}/6 | {r['n_eval_budget_ok']}/6 | "
                f"{r['n_eval_risk_ok']}/6 | **{r['n_all_conditions_pass']}/6** | "
                f"{r['mean_full_c100']:.2f} / {r['all_conditions_mean_full_c100']:.2f} | "
                f"{r['worst_group_c100']:.2f} / {r['all_conditions_worst_group_c100']:.2f} | "
                f"{mrsk} | {', '.join(r['failures']) if r['failures'] else '无'} |"
            )

    lines.extend([
        "",
        "## 二、WP17 历史独立队列与 Pilot-300 实际美元复核（P0 严格装载，`M=320`, 20 次划分）",
        "",
        "| 队列 (`n`, `H`, 计费) | 奇数失配 | `P / Odd` (`C100`) | `S / S_Odd` (`C100`) | `K6 / K6_Odd` (`C100`) | `K2→Exact / Odd` (`C100`) | `S_Odd vs K2_Odd` 成本比 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for qkey, qr in payload["historical_cohorts"].items():
        a = qr["arms"]
        h = qr["horizon"]
        s_odd = a[f"S_Odd{h}"]
        k2_odd = a[f"K2_then_Exact{h}_Odd"]
        p_odd = a[f"Odd{h}"]
        k6s = f"{a['K6']['full_c100']:.2f} / {a['K6_Odd']['full_c100']:.2f}" if "K6" in a else "-"
        ratio_s = f"{(s_odd['cond_mean_cost'] / k2_odd['cond_mean_cost']):.3f}×" if (s_odd["cond_mean_cost"] and k2_odd["cond_mean_cost"]) else "NA"
        lines.append(
            f"| `{qkey}` (`n={qr['n_problems']}, H={h}, {qr['cost_unit']}`) | **0** | "
            f"{a['P']['full_c100']:.2f} / {p_odd['full_c100']:.2f} | "
            f"{a['Stable']['full_c100']:.2f} / **{s_odd['full_c100']:.2f}** | "
            f"{k6s} | {a['K2_then_Exact']['full_c100']:.2f} / {k2_odd['full_c100']:.2f} | {ratio_s} |"
        )

    (OUT_DIR / "E8_HISTORICAL_CHECK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    p711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    loso_rep = _devmath711_loso_worst_group(p711)

    # WP17 Stage 2 historical queues (strict P0 loading)
    hist: dict[str, Any] = {}
    q_omni = _load_stage2_queue_strict("Math_Omni_Disjoint", "qwen_prm_scores.jsonl", k_max=8, het_interleave=True)
    hist["Math_Omni_Disjoint_QwenPRM"] = _eval_cohort_suite("Math_Omni_Disjoint_QwenPRM", q_omni["paths"], q_omni["scores"], q_omni["gids"], q_omni["pids"], q_omni["refs"], horizon=8, het_tier1_agree=True)

    q_alt = _load_stage2_queue_strict("Math_Omni_Disjoint", "llama_alt_prm_scores.jsonl", k_max=8, het_interleave=True)
    hist["Math_Omni_Disjoint_AltLlamaPRM"] = _eval_cohort_suite("Math_Omni_Disjoint_AltLlamaPRM", q_alt["paths"], q_alt["scores"], q_alt["gids"], q_alt["pids"], q_alt["refs"], horizon=8, het_tier1_agree=True)

    q_glm_mm = _load_stage2_queue_strict("CrossModel_GLM53_MiniMaxM31", "qwen_prm_scores.jsonl", k_max=8, het_interleave=True)
    hist["CrossModel_GLM53_MiniMaxM31"] = _eval_cohort_suite("CrossModel_GLM53_MiniMaxM31", q_glm_mm["paths"], q_glm_mm["scores"], q_glm_mm["gids"], q_glm_mm["pids"], q_glm_mm["refs"], horizon=8, het_tier1_agree=True)

    q_homo = _load_stage2_queue_strict("Homogeneous_Qwen36_35B", "qwen_prm_scores.jsonl", k_max=8, het_interleave=False)
    hist["Homogeneous_Qwen36_35B_hetFalse"] = _eval_cohort_suite("Homogeneous_Qwen36_35B_hetFalse", q_homo["paths"], q_homo["scores"], q_homo["gids"], q_homo["pids"], q_homo["refs"], horizon=8, het_tier1_agree=False)

    # K32_Extension (n=60): strictly assemble once at k_max=32, then evaluate H=8, 16, 32 prefixes
    s2_man = json.loads((STAGE2_DATA_DIR / "stage2_datasets_manifest.json").read_text(encoding="utf-8"))
    k32_sub = set(s2_man["k32_extension_ids"]["high_roi_hard_math"]) | set(s2_man["k32_extension_ids"]["low_roi_easy_math"])
    q_k32 = _load_stage2_queue_strict(
        "Math_Omni_Disjoint",
        "qwen_prm_scores.jsonl",
        k_max=32,
        het_interleave=True,
        prob_subset=k32_sub,
        extra_trace_path=STAGE2_TRACES_DIR / "K32_Extension" / "traces_k32.jsonl",
        extra_score_path=STAGE2_TRACES_DIR / "K32_Extension" / "qwen_prm_scores.jsonl",
    )
    if len(q_k32["paths"]) != 60 or int(q_k32["integrity"].get("n_violations", -1)) != 0:
        raise AssertionError(f"Unexpected K32_Extension integrity/count: n={len(q_k32['paths'])}, integrity={q_k32['integrity']}")
    for h_ext in (8, 16, 32):
        sub_paths = [seq[:h_ext] for seq in q_k32["paths"]]
        sub_scores = [sc[:h_ext] for sc in q_k32["scores"]]
        hist[f"K32_Extension_H{h_ext}"] = _eval_cohort_suite(
            f"K32_Extension_H{h_ext}", sub_paths, sub_scores, q_k32["gids"], q_k32["pids"], q_k32["refs"], horizon=h_ext, het_tier1_agree=True
        )

    # Historical Phase-4 / Diagnostic cohorts (strict P0 loading; shared frozen200 wmaps allow extra keys)
    for cname in ("DS_GLM_frozen200", "Llama_frozen200", "BeyondAIME-100"):
        ds = cohorts[cname]
        wkeys = list(ds["wmaps"].keys())
        wkey = "p_adapt" if "p_adapt" in wkeys else ("p_zs" if "p_zs" in wkeys else wkeys[0])
        p_rows, t_rows = _build_devmath_prob_and_trace_rows(cname, ds)
        raw_rows = [{"trace_key": str(k), "ep1_prob": v} for k, v in ds["wmaps"][wkey].items()]
        raw_s_map, skip_k, pre_v = load_raw_score_rows(raw_rows)
        bun = assemble_trace_paths(
            p_rows,
            t_rows,
            raw_s_map,
            k_max=8,
            mode="strict",
            het_interleave=True,
            allow_extra_score_keys=True,
            pre_violations=pre_v,
            skipped_score_keys=skip_k,
        )
        ref_map = _load_full_ref_map("frozen200" if "frozen200" in cname else cname)
        epaths, escores, erefs = [], [], []
        for pid, seq in zip(bun.pids, bun.paths, strict=True):
            ref = seq[0].get("reference_answer") or ref_map.get(str(pid))
            hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
            gseq = _build_graded_seq(seq, hits)
            epaths.append(gseq)
            escores.append([float(t["ep1_prob"]) for t in gseq])
            erefs.append(ref)
        if not epaths or int(bun.stats.get("n_violations", -1)) != 0:
            raise AssertionError(f"Unexpected cohort {cname} state: n={len(epaths)}, stats={bun.stats}")
        hist[f"{cname}_{wkey}"] = _eval_cohort_suite(f"{cname}_{wkey}", epaths, escores, list(bun.gids), list(bun.pids), erefs, horizon=8, het_tier1_agree=True)

    # Pilot-300 (n=300, strictly read-only actual reconciled USD!)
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
    p3_bounds = compute_missing_retry_bounds(
        raw_p3_traces,
        p3_lock["cost_table_usd"],
        prm_lat_map,
        lambda tr: "GLM-5.3-Flash" if tr.get("side") == "glm53" else "MiniMax-M3.1-Flash",
        prm_trunc_map=prm_trunc_map,
    )
    p3_paths, p3_scores, p3_refs = [], [], []
    for pid, seq in zip(p3_bun.pids, p3_bun.paths, strict=True):
        ref = p3_ref.get(str(pid))
        hits, _, _ = _grade_seq_traces(str(pid), seq, ref, angle_mode="strict", needs_audit_policy="keep_orig")
        gseq = _build_graded_seq(seq, hits)
        p3_paths.append(gseq)
        p3_scores.append([float(t["ep1_prob"]) for t in gseq])
        p3_refs.append(ref)
    for bkey, hlabel in (("recorded_lower", "Pilot300_ReadOnly_ActualUSD_Lower"), ("median_retry_mid", "Pilot300_ReadOnly_RetryMidUSD")):
        cmap = p3_bounds["cost_maps"][bkey]
        hist[hlabel] = _eval_cohort_suite(
            hlabel,
            p3_paths,
            p3_scores,
            list(p3_bun.gids),
            list(p3_bun.pids),
            p3_refs,
            horizon=8,
            het_tier1_agree=True,
            trace_cost_fn=lambda tr, cm=cmap: float(cm[str(tr["trace_key"])]),
        )
        hist[hlabel]["screening_verdict_note"] = "Original WP18 Pilot-300 pre-registered screening verdict remains FAIL; shown purely for historical actual-USD audit."

    payload = {
        "schema_version": "wp19_e8_historical_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "sharppar" / "parallel" / "stopping_theory.py",
                REPO_ROOT / "src" / "sharppar" / "parallel" / "certification.py",
            ],
            input_paths={
                "e3_oof": E3_NPZ_PATH,
                "pilot300_traces": PILOT_TRACES_PATH,
                "stage2_manifest": STAGE2_DATA_DIR / "stage2_datasets_manifest.json",
            },
            config={"alpha": ALPHA, "budget_frac": BUDGET_FRAC, "n_hypotheses": [80, 320]},
            seeds={"split_seeds": list(range(20))},
        ),
        "excluded_non_math_cohorts": ["Open_MultiHop_QA_Hotpot", "Science_MCQ_MMLU_Pro"],
        "devmath711_loso": loso_rep,
        "historical_cohorts": hist,
    }
    _write_json(OUT_DIR / "e8_historical_check.json", payload)
    _write_e8_md(payload)
    print(f"E8 completed in {payload['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
