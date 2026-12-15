"""Read-only grading & prefix-causal clustering sensitivity audit for WP-17 historical math cohorts.

Strictly read-only on `results/track2-frozen200/` and all historical WP-16/WP-17 data.
Writes outputs exclusively to `results/pact_wp17_grading_audit/`.

Checks two orthogonal properties across Pooled-Math-911 (DevMath-711 + frozen200):
  1. Exact-Stop algebraic equivalence under unified v2 online prefix-causal clustering.
  2. Sensitivity of J-share (pseudo-disagreement), G-F recovery gain (pseudo-correction),
     correctness (C100), and risk (Risk%) to mathematical equivalence errors.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact.math_equivalence import (
    offline_grade_math_answer,
    online_prefix_cluster_answers,
)
from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_round0 import _clipped_sfn, _extract_paths_and_gids
from scripts.wp16_evaluators import evaluate_5arm_paths
from scripts.wp17_common import load_all_diagnostic_cohorts, load_jsonl
from scripts.wp18_core import clip01, evaluate_sfg_for_path

OUT_DIR = REPO_ROOT / "results" / "pact_wp17_grading_audit"

ANSWER_KEY_PATHS: dict[str, Path] = {
    "frozen200": REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "answer_key.jsonl",
    "fresh2025": REPO_ROOT / "results" / "wodag_v2_phase4" / "fresh2025" / "dataset" / "answer_key.jsonl",
    "BlindDeepMath-100": REPO_ROOT / "results" / "pact_wp14_deepmath100" / "dataset" / "answer_key.jsonl",
    "Blind2026-90": REPO_ROOT / "results" / "pact_wp14_blind" / "blind2026_90_answer_key.jsonl",
    "P1_Blind120": REPO_ROOT / "results" / "pact_p1_blind120" / "dataset" / "answer_key.jsonl",
    "B1_New140": REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_answer_key.jsonl",
}


def _load_ref_map(cname: str) -> dict[str, str]:
    p = ANSWER_KEY_PATHS.get(cname)
    if p is None or not p.is_file():
        return {}
    return {
        str(r["problem_id"]): str(r["reference_answer"])
        for r in load_jsonl(p)
        if r.get("problem_id") is not None and r.get("reference_answer") is not None
    }


def _audit_one_cohort(
    cname: str,
    ds: dict[str, Any],
    *,
    tau: float = 0.40,
    wmap_name: str = "p_adapt",
) -> dict[str, Any]:
    paths_raw, _gids, _ = _extract_paths_and_gids(ds, mode="het", max_per_fam=4)
    sfn_raw = _clipped_sfn(ds["wmaps"][wmap_name])
    scores_list = [[clip01(sfn_raw(t)) for t in seq[:8]] for seq in paths_raw]

    # Trace-level offline grading v2 sensitivity (pure symbolic v2, zero manual overrides)
    ref_map = _load_ref_map(cname)
    n_valid_traces = 0
    n_valid_traces_with_ref = 0
    n_false_to_sym_true = 0
    n_false_to_needs_audit = 0
    n_true_to_sym_false = 0
    false_to_true_examples: list[dict[str, Any]] = []
    needs_audit_examples: list[dict[str, Any]] = []
    affected_pids_label: set[str] = set()

    # Build v2 paths (online prefix-causal clustering v2 + conservative v2 labels keeping NEEDS_AUDIT as orig)
    paths_v2_cluster_orig_label: list[list[dict[str, Any]]] = []
    paths_v2_both: list[list[dict[str, Any]]] = []
    cluster_changed_pids: set[str] = set()

    for pid, seq in zip(ds["pids"], paths_raw, strict=True):
        seq8 = seq[:8]
        raw_ans = [
            None if (is_truncated_trace(t) or not t.get("extracted_answer")) else str(t["extracted_answer"])
            for t in seq8
        ]
        cl_v2 = online_prefix_cluster_answers(raw_ans)
        # Verify strict prefix-causal invariance on every historical math problem
        for k_chk in range(1, len(raw_ans) + 1):
            assert online_prefix_cluster_answers(raw_ans[:k_chk]) == cl_v2[:k_chk], (
                f"Prefix leakage on {cname}/{pid}@{k_chk}"
            )

        raw_k4_uniq = len({a.strip() for a in raw_ans[:4] if a is not None})
        v2_k4_uniq = len({c for c in cl_v2[:4] if c is not None})
        if v2_k4_uniq < raw_k4_uniq:
            cluster_changed_pids.add(str(pid))

        seq_cl_only: list[dict[str, Any]] = []
        seq_both: list[dict[str, Any]] = []
        for t, cl in zip(seq8, cl_v2, strict=True):
            ext = t.get("extracted_answer")
            ref = t.get("reference_answer") or ref_map.get(str(pid))
            orig_c = bool(t.get("correct"))
            new_c = orig_c
            if not is_truncated_trace(t) and ext and str(ext).strip():
                n_valid_traces += 1
                if ref is not None and str(ref).strip():
                    n_valid_traces_with_ref += 1
                    gres = offline_grade_math_answer(str(ext), str(ref))
                    if not orig_c and gres.status == "CORRECT":
                        n_false_to_sym_true += 1
                        new_c = True
                        affected_pids_label.add(str(pid))
                        if len(false_to_true_examples) < 12:
                            false_to_true_examples.append(
                                {"pid": str(pid), "extracted": str(ext), "ref": str(ref)}
                            )
                    elif not orig_c and gres.status == "NEEDS_AUDIT":
                        n_false_to_needs_audit += 1
                        if len(needs_audit_examples) < 10:
                            needs_audit_examples.append(
                                {"pid": str(pid), "extracted": str(ext), "ref": str(ref)}
                            )
                    elif orig_c and gres.status == "INCORRECT":
                        n_true_to_sym_false += 1

            t_cl = dict(t)
            if cl is not None:
                t_cl["extracted_answer"] = cl
            seq_cl_only.append(t_cl)

            t_both = dict(t_cl)
            t_both["correct"] = new_c
            seq_both.append(t_both)

        paths_v2_cluster_orig_label.append(seq_cl_only)
        paths_v2_both.append(seq_both)

    def _run_regime(paths_use: list[list[dict[str, Any]]]) -> dict[str, Any]:
        # Build trace-id-indexed score lookup so scorefn is invariant to extracted_answer canonicalization
        s_lookup = {
            id(tr): w
            for seq, ws in zip(paths_use, scores_list, strict=True)
            for tr, w in zip(seq, ws, strict=True)
        }

        def _sfn(t: dict[str, Any]) -> float:
            return s_lookup.get(id(t), 0.0)

        es = evaluate_5arm_paths(
            paths_use,
            _sfn,
            (2, 4, 6, 8),
            np.asarray([tau], dtype=np.float64),
            m=1.0,
            het_tier1_agree=True,
            assert_exact=True,
        )
        aud = es["audit"]
        es_mismatch = (
            int(aud["exact_acc_mismatch"])
            + int(aud["exact_ans_mismatch"])
            + int(aud["exact_corr_mismatch"])
            + int(aud["pact_pruned_vs_unpruned_mismatch"])
        )

        n = len(paths_use)
        n_j = 0
        j_pids: list[str] = []
        n_gf_pos = 0
        gf_pids: list[str] = []
        n_fs_pos = 0
        y_s = w_s = y_g = w_g = 0
        for pid, seq, ws in zip(ds["pids"], paths_use, scores_list, strict=True):
            sfg = evaluate_sfg_for_path(seq, ws, k=4, horizon=8, tau=tau, m=1.0, assert_identities=True)
            if sfg["in_J"]:
                n_j += 1
                j_pids.append(str(pid))
                if int(sfg["y_g"]) > int(sfg["y_f"]):
                    n_gf_pos += 1
                    gf_pids.append(str(pid))
                if int(sfg["y_f"]) > int(sfg["y_s"]):
                    n_fs_pos += 1
            y_s += int(sfg["y_s"])
            w_s += int(sfg["w_s"])
            y_g += int(sfg["y_s"] if sfg["prefix_committed"] else sfg["y_g"])
            w_g += int(sfg["w_s"] if sfg["prefix_committed"] else sfg["w_g"])

        acc_g = y_g + w_g
        acc_s = y_s + w_s
        return {
            "n": n,
            "exact_stop_mismatch_total": es_mismatch,
            "n_J": n_j,
            "J_share_pct": round(100.0 * n_j / n, 2),
            "J_pids": j_pids,
            "n_g_minus_f_pos": n_gf_pos,
            "g_minus_f_pos_pids": gf_pids,
            "n_f_minus_s_pos": n_fs_pos,
            "stop_c100": round(100.0 * y_s / n, 2),
            "stop_risk_pct": round(100.0 * w_s / acc_s, 2) if acc_s else 0.0,
            "resolve_c100": round(100.0 * y_g / n, 2),
            "resolve_risk_pct": round(100.0 * w_g / acc_g, 2) if acc_g else 0.0,
            "exact_stop_k8_mean_samples": round(float(np.mean(es["exact_exit_k"][0])), 3),
        }

    reg_orig = _run_regime([p[:8] for p in paths_raw])
    reg_cl = _run_regime(paths_v2_cluster_orig_label)
    reg_both = _run_regime(paths_v2_both)

    pseudo_j_n = reg_orig["n_J"] - reg_both["n_J"]
    pseudo_gf_n = reg_orig["n_g_minus_f_pos"] - reg_both["n_g_minus_f_pos"]

    return {
        "cohort": cname,
        "n_problems": len(ds["pids"]),
        "n_problems_with_ref": sum(1 for pid in ds["pids"] if str(pid) in ref_map),
        "n_valid_traces": n_valid_traces,
        "n_valid_traces_with_ref": n_valid_traces_with_ref,
        "trace_grade_audit": {
            "orig_false_to_sym_true": n_false_to_sym_true,
            "orig_false_to_needs_audit": n_false_to_needs_audit,
            "orig_true_to_sym_false": n_true_to_sym_false,
            "n_pids_with_sym_false_to_true": len(affected_pids_label),
            "n_pids_with_k4_cluster_collapse": len(cluster_changed_pids),
            "examples_false_to_true": false_to_true_examples,
            "examples_needs_audit": needs_audit_examples,
        },
        "orig": reg_orig,
        "v2_cluster_only": reg_cl,
        "v2_cluster_and_sym_grade": reg_both,
        "delta_summary": {
            "pseudo_J_eliminated_n": pseudo_j_n,
            "pseudo_J_share_of_orig_J_pct": round(100.0 * pseudo_j_n / reg_orig["n_J"], 2) if reg_orig["n_J"] else 0.0,
            "pseudo_gf_eliminated_n": pseudo_gf_n,
            "delta_resolve_c100_pp": round(reg_both["resolve_c100"] - reg_orig["resolve_c100"], 2),
            "delta_resolve_risk_pp": round(reg_both["resolve_risk_pct"] - reg_orig["resolve_risk_pct"], 2),
            "delta_exact_stop_samples": round(
                reg_both["exact_stop_k8_mean_samples"] - reg_orig["exact_stop_k8_mean_samples"], 3
            ),
        },
    }


def _aggregate_group(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    n = sum(r["n_problems"] for r in rows)
    n_with_ref = sum(r["n_problems_with_ref"] for r in rows)
    n_vt = sum(r["n_valid_traces"] for r in rows)
    n_vt_ref = sum(r["n_valid_traces_with_ref"] for r in rows)
    f2t = sum(r["trace_grade_audit"]["orig_false_to_sym_true"] for r in rows)
    f2na = sum(r["trace_grade_audit"]["orig_false_to_needs_audit"] for r in rows)
    t2f = sum(r["trace_grade_audit"]["orig_true_to_sym_false"] for r in rows)
    j_old = sum(r["orig"]["n_J"] for r in rows)
    j_new = sum(r["v2_cluster_and_sym_grade"]["n_J"] for r in rows)
    gf_old = sum(r["orig"]["n_g_minus_f_pos"] for r in rows)
    gf_new = sum(r["v2_cluster_and_sym_grade"]["n_g_minus_f_pos"] for r in rows)
    es_mis = sum(r["v2_cluster_and_sym_grade"]["exact_stop_mismatch_total"] for r in rows)
    c100_old = sum(r["orig"]["resolve_c100"] * r["n_problems"] for r in rows) / n
    c100_new = sum(r["v2_cluster_and_sym_grade"]["resolve_c100"] * r["n_problems"] for r in rows) / n
    es_s_old = sum(r["orig"]["exact_stop_k8_mean_samples"] * r["n_problems"] for r in rows) / n
    es_s_new = sum(r["v2_cluster_and_sym_grade"]["exact_stop_k8_mean_samples"] * r["n_problems"] for r in rows) / n
    return {
        "group": name,
        "n_problems": n,
        "n_problems_with_ref": n_with_ref,
        "n_valid_traces": n_vt,
        "n_valid_traces_with_ref": n_vt_ref,
        "orig_false_to_sym_true": f2t,
        "orig_false_to_needs_audit": f2na,
        "orig_true_to_sym_false": t2f,
        "exact_stop_mismatch_v2_total": es_mis,
        "J_orig_n": j_old,
        "J_v2_n": j_new,
        "pseudo_J_eliminated_n": j_old - j_new,
        "pseudo_J_share_pct": round(100.0 * (j_old - j_new) / j_old, 2) if j_old else 0.0,
        "gf_pos_orig_n": gf_old,
        "gf_pos_v2_n": gf_new,
        "pseudo_gf_eliminated_n": gf_old - gf_new,
        "pseudo_gf_share_pct": round(100.0 * (gf_old - gf_new) / gf_old, 2) if gf_old else 0.0,
        "resolve_c100_orig": round(c100_old, 2),
        "resolve_c100_v2": round(c100_new, 2),
        "delta_resolve_c100_pp": round(c100_new - c100_old, 2),
        "exact_stop_mean_samples_orig": round(es_s_old, 3),
        "exact_stop_mean_samples_v2": round(es_s_new, 3),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    per_cohort = [_audit_one_cohort(cname, cohorts[cname], tau=0.40, wmap_name="p_adapt") for cname in MATH_SOURCE_COHORTS]

    agg_pooled = _aggregate_group(per_cohort, "Pooled-Math-911")
    agg_dev = _aggregate_group([r for r in per_cohort if r["cohort"] != "frozen200"], "DevMath-711")
    agg_f200 = _aggregate_group([r for r in per_cohort if r["cohort"] == "frozen200"], "frozen200")

    payload = {
        "meta": {
            "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "git_head": _git_head(),
            "tau": 0.40,
            "prm": "p_adapt",
            "read_only_guarantee": "No historical or track2-frozen200 files modified.",
        },
        "aggregates": {
            "Pooled-Math-911": agg_pooled,
            "DevMath-711": agg_dev,
            "frozen200": agg_f200,
        },
        "per_cohort": per_cohort,
    }
    (OUT_DIR / "wp17_math_grading_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# WP-17 历史数学队列只读判分与等价性敏感性审计报告（Pooled-Math-911）",
        "",
        f"- **UTC 时间**：`{payload['meta']['utc_timestamp']}` · **Git HEAD**：`{payload['meta']['git_head']}`",
        "- **严格只读声明**：本审计未改动 `results/track2-frozen200/` 及任何 WP-16/WP-17 已发布数据与数字；仅使用纯符号 v2 双轨判分/前缀因果聚类器做只读敏感性复算（`NEEDS_AUDIT` 保守保留原标签，另行显式计入待审计数）。",
        "",
        "## 1. 两项独立检验总览（`p_adapt @ τ=0.40`）",
        "",
        f"1. **Exact-Stop 代数等价性检验（统一新在线前缀聚类规则下）**：全 `Pooled-Math-911` 违例总数 = **`{agg_pooled['exact_stop_mismatch_v2_total']}`**（`DevMath-711 = {agg_dev['exact_stop_mismatch_v2_total']}`, `frozen200 = {agg_f200['exact_stop_mismatch_v2_total']}`），且全部 911 题均通过运行时前缀因果不变性断言。",
        "2. **语义等价性误差对伪分歧 (`J`)、伪纠错 (`G-F`) 与正确率的影响**：",
        "",
        "| 队列汇总 | 题数 | 有效轨迹 | 确定冤杀 (`False→True`) | 显式待审 (`NEEDS_AUDIT`) | 反向 (`True→False`) | `J` (`旧→新`, 伪 `J` 占比) | `G-F>0` (`旧→新`, 伪纠错占比) | `Re-solve C100` (`旧→新`) | `ExactStop` 均样本 (`旧→新`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g in (agg_pooled, agg_dev, agg_f200):
        lines.append(
            f"| **{g['group']}** | {g['n_problems']} | {g['n_valid_traces']} | `{g['orig_false_to_sym_true']}` | "
            f"`{g['orig_false_to_needs_audit']}` | `{g['orig_true_to_sym_false']}` | "
            f"`{g['J_orig_n']}→{g['J_v2_n']}` (`{g['pseudo_J_share_pct']}%`) | "
            f"`{g['gf_pos_orig_n']}→{g['gf_pos_v2_n']}` (`{g['pseudo_gf_share_pct']}%`) | "
            f"`{g['resolve_c100_orig']}→{g['resolve_c100_v2']}` (`{g['delta_resolve_c100_pp']:+.2f}pp`) | "
            f"`{g['exact_stop_mean_samples_orig']}→{g['exact_stop_mean_samples_v2']}` |"
        )

    lines.extend([
        "",
        "## 2. 分队列明细",
        "",
        "| 队列 | 题数 | 冤杀轨迹 (`False→True`) | 待审 (`NEEDS_AUDIT`) | `J` (`旧→新`) | `G-F>0` (`旧→新`) | `Re-solve C100` (`旧→新`) | `Re-solve Risk%` (`旧→新`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in per_cohort:
        tg = r["trace_grade_audit"]
        o = r["orig"]
        v = r["v2_cluster_and_sym_grade"]
        lines.append(
            f"| `{r['cohort']}` | {r['n_problems']} | `{tg['orig_false_to_sym_true']}` (`{tg['n_pids_with_sym_false_to_true']}` 题) | "
            f"`{tg['orig_false_to_needs_audit']}` | `{o['n_J']}→{v['n_J']}` | `{o['n_g_minus_f_pos']}→{v['n_g_minus_f_pos']}` | "
            f"`{o['resolve_c100']}→{v['resolve_c100']}` | `{o['resolve_risk_pct']}%→{v['resolve_risk_pct']}%` |"
        )

    out_md = OUT_DIR / "WP17_MATH_GRADING_AUDIT_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[wp17-math-audit] COMPLETE -> {out_md}")
    print(json.dumps(payload["aggregates"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
