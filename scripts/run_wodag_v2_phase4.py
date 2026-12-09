"""Phase 4 (#60): Comprehensive Generalization Suite
1) P1-a Cross-Model Pair Scaling: DeepSeek-v4.1-Flash + GLM-5.3-Flash on frozen200 (N=200)
2) P1-b Anti-Contamination Temporal OOD: AIME 2025 (30) + HMMT Feb 2025 (30) with lora_no_a25_ep1 + stage2a_16d_no_aime2025_model.json
3) P1-c Cross-Domain Boundary Stress Test: GPQA-Diamond (N=198)
4) P2 Cross-Architecture Verifier-Agnostic Summary: RLHFlow/Llama3.1-8B-PRM-Deepseek-Data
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
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.wodag_v2 import (
    STEP_FEATURE_NAMES,
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    compute_decoupled_confidence,
    compute_tie_averaged_aurc,
    ensure_canonical_answers,
    extract_step_features,
    paired_cluster_bootstrap_delta,
    pre_canonicalize_records,
    predict_logreg,
    route_hetero_problem,
)

TRACK2_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_track2")
PHASE0_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase0")
PHASE2_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase2")
PHASE4_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase4")

LOCKED_ROUTING = RoutingConfig(
    mode="2to4to8",
    tier1_tau=0.50,
    tier2_tau=0.50,
    tier2_min_votes=3,
    conf_rule="WinSum_over_K",
    lam=0.5,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@lru_cache(maxsize=8192)
def _asc_dirichlet_pmax(sorted_counts: tuple[int, ...], n_mc: int = 4000, seed: int = 42) -> float:
    if not sorted_counts:
        return 0.0
    if len(sorted_counts) == 1:
        alpha = np.asarray([sorted_counts[0] + 1.0, 1.0], dtype=np.float64)
        draws = np.random.default_rng(seed).dirichlet(alpha, size=n_mc)
        return float(np.mean(draws[:, 0] > draws[:, 1]))
    alpha = np.asarray([c + 1.0 for c in sorted_counts], dtype=np.float64)
    draws = np.random.default_rng(seed).dirichlet(alpha, size=n_mc)
    return float(np.mean(draws[:, 0] > np.max(draws[:, 1:], axis=1)))


def _run_esc_causal(seq: list[dict[str, Any]], window: int) -> tuple[list[dict[str, Any]], int]:
    n = len(seq)
    for end in range(window, n + 1, window):
        win = seq[end - window : end]
        cans = ensure_canonical_answers(win)
        valid_c = [c for t, c in zip(win, cans) if (not t.get("is_length_truncated")) and (c is not None)]
        if len(valid_c) == window and len(set(valid_c)) == 1:
            return seq[:end], end
    return seq, n


def _run_asc_causal(seq: list[dict[str, Any]], p_stop: float, min_k: int = 2) -> tuple[list[dict[str, Any]], int]:
    n = len(seq)
    for end in range(min_k, n + 1):
        prefix = seq[:end]
        cans = ensure_canonical_answers(prefix)
        valid_c = [c for t, c in zip(prefix, cans) if (not t.get("is_length_truncated")) and (c is not None)]
        if not valid_c:
            continue
        counts = collections.Counter(valid_c)
        if _asc_dirichlet_pmax(tuple(sorted(counts.values(), reverse=True))) >= p_stop:
            return prefix, end
    return seq, n


def _trace_calib(records: list[dict[str, Any]], score_map: dict[str, float], n_bins: int = 10) -> dict[str, Any]:
    valid = [r for r in records if not r.get("skip_prm") and r["trace_key"] in score_map]
    if not valid:
        return {"n": 0}
    p = np.clip(np.asarray([float(score_map[r["trace_key"]]) for r in valid], dtype=np.float64), 0.0, 1.0)
    y = np.asarray([1.0 if r["correct"] else 0.0 for r in valid], dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        mask = (p >= lo) & (p <= hi) if bi == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / len(p)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    au = compute_auroc(p.tolist(), [0 if yi == 1.0 else 1 for yi in y])
    return {
        "n": len(valid),
        "pos_rate": round(float(np.mean(y)), 4),
        "auroc": round(float(au), 4) if au is not None else None,
        "ece": round(ece, 5),
        "brier": round(brier, 5),
    }


def _apply_stage2a_model(valid_meta: list[dict[str, Any]], s0_map: dict[str, dict[str, Any]], model_path: Path) -> dict[str, float]:
    cfg = json.loads(model_path.read_text(encoding="utf-8"))
    assert list(cfg["feature_names"]) == list(STEP_FEATURE_NAMES)
    assert cfg.get("apply_prior_shift") is False
    sub = [r for r in valid_meta if (not r.get("skip_prm")) and (r["trace_key"] in s0_map)]
    feats = extract_step_features(sub, s0_map)
    preds = predict_logreg(
        feats.matrix,
        np.asarray(cfg["mu"], dtype=np.float64),
        np.asarray(cfg["sd"], dtype=np.float64),
        np.asarray(cfg["w"], dtype=np.float64),
        float(cfg["b"]),
    )
    return {tk: float(p) for tk, p in zip(feats.trace_keys, preds)}


def _normalize_gpqa_meta(meta: list[dict[str, Any]], answer_key_path: Path) -> None:
    """Normalize GPQA choice answers robustly (handles A, (A), \\text{A}, Option A, etc.)."""
    kmap = {str(r["problem_id"]): str(r["reference_answer"]).strip().upper() for r in _load_jsonl(answer_key_path)}
    for r in meta:
        pid = str(r["problem_id"])
        ref = kmap.get(pid)
        if not ref or r.get("is_length_truncated"):
            continue
        raw = str(r.get("extracted_answer") or "").strip()
        m = re.match(r"^(?:\\text\{)?\(?([A-Da-d])\)?\}?\.?$", raw)
        if not m:
            m = re.search(r"\b([A-D])\b", raw)
        if m:
            letter = m.group(1).upper()
            r["extracted_answer"] = letter
            r["correct"] = (letter == ref)


def _eval_paired_cohort(
    suite_name: str,
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    fam_a_label: str,
    fam_b_label: str,
    wmaps: dict[str, dict[str, float]],
    *,
    n_perms: int = 100,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Unified Phase 4 causal MC evaluation for any paired heterogeneous cohorts."""
    verifiers = [v for v in ("Stage0_last", "Stage2A_16d", "Stage2B_ep1", "Hybrid_Tri_16d") if v in wmaps]
    methods = [
        f"Homo_{fam_a_label}_K4_SC",
        f"Homo_{fam_b_label}_K4_SC",
        "Hetero_K4_SC",
        "Hetero_K8_SC",
        "Adap2to4to8_Ungated_SC",
        f"ESC_W2_Homo_{fam_b_label}",
        "ESC_W2_Hetero",
        f"ASC_p0.90_Homo_{fam_b_label}",
        "ASC_p0.90_Hetero",
        f"Homo_{fam_b_label}_K4+Hybrid_Tri_16d",
        "Hetero_K8+Hybrid_Tri_16d",
    ] + [f"RiCL_{v}" for v in verifiers]

    pooled: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    draw_metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in methods}
    tier_counts = collections.Counter()

    rng = random.Random(seed)
    cfg_ung = RoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, conf_rule="CARE", lam=0.5)

    for _ in range(n_perms):
        per_draw: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
        per_k: dict[str, list[int]] = {m: [] for m in methods}
        for pid in pids:
            a_tr = list(fam_a_by_pid[pid])
            b_tr = list(fam_b_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            a_k2, b_k2 = a_k4[:2], b_k4[:2]
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
            gid = str(a_k4[0]["question_group_id"])

            def _push(mname: str, trs: list[dict[str, Any]], has_ans: bool, corr: bool, conf: float, k_u: int, tok: int | None = None) -> None:
                ttok = sum(int(t["total_tokens"]) for t in trs) if tok is None else tok
                it = TrustworthyItem(pid, gid, mname, has_ans, corr, conf, ttok)
                per_draw[mname].append(it)
                pooled[mname].append(it)
                per_k[mname].append(k_u)

            for mname, trs in (
                (f"Homo_{fam_a_label}_K4_SC", a_k4),
                (f"Homo_{fam_b_label}_K4_SC", b_k4),
                ("Hetero_K4_SC", a_k2 + b_k2),
                ("Hetero_K8_SC", a_k4 + b_k4),
            ):
                rc, cc = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
                _push(mname, trs, rc["majority_answer"] is not None, bool(rc["majority_correct"]), cc, len(trs))

            ung = route_hetero_problem(a_k4, b_k4, lambda t: 1.0 if not t.get("skip_prm") else 0.0, cfg_ung)
            _push("Adap2to4to8_Ungated_SC", [], ung.has_answer, ung.correct, ung.confidence, ung.k_used, ung.total_tokens)

            for mname, seq, algo, param in (
                (f"ESC_W2_Homo_{fam_b_label}", b_k4, "esc", 2),
                ("ESC_W2_Hetero", interleaved, "esc", 2),
                (f"ASC_p0.90_Homo_{fam_b_label}", b_k4, "asc", 0.90),
                ("ASC_p0.90_Hetero", interleaved, "asc", 0.90),
            ):
                pref, k_u = _run_esc_causal(seq, int(param)) if algo == "esc" else _run_asc_causal(seq, float(param))
                rp, cp = compute_decoupled_confidence(pref, [1.0] * len(pref), rule="CARE", lam=0.5)
                _push(mname, pref, rp["majority_answer"] is not None, bool(rp["majority_correct"]), cp, k_u)

            tri_wm = wmaps["Hybrid_Tri_16d"]
            tri_sfn = lambda t: 0.0 if t.get("skip_prm") else float(tri_wm.get(str(t["trace_key"]), 0.0))
            for mname, trs in ((f"Homo_{fam_b_label}_K4+Hybrid_Tri_16d", b_k4), ("Hetero_K8+Hybrid_Tri_16d", a_k4 + b_k4)):
                rh, ch = compute_decoupled_confidence(trs, [tri_sfn(t) for t in trs], rule="WinSum_over_K", lam=0.5)
                _push(mname, trs, rh["majority_answer"] is not None, bool(rh["majority_correct"]), ch, len(trs))

            for v in verifiers:
                wm = wmaps[v]
                sfn = lambda t, _wm=wm: 0.0 if t.get("skip_prm") else float(_wm.get(str(t["trace_key"]), 0.0))
                vr = route_hetero_problem(a_k4, b_k4, sfn, LOCKED_ROUTING)
                _push(f"RiCL_{v}", [], vr.has_answer, vr.correct, vr.confidence, vr.k_used, vr.total_tokens)
                if v == "Hybrid_Tri_16d":
                    tier_counts[f"Tier_{vr.exit_tier}"] += 1

        for m in methods:
            its = per_draw[m]
            draw_metrics[m]["acc"].append(sum(1 for x in its if x.has_answer and x.correct) / len(its))
            draw_metrics[m]["aurc"].append(compute_tie_averaged_aurc(its))
            au = compute_auroc([x.confidence for x in its], [0 if (x.has_answer and x.correct) else 1 for x in its])
            if au is not None:
                draw_metrics[m]["auroc"].append(float(au))
            draw_metrics[m]["avg_k"].append(sum(per_k[m]) / len(its))
            draw_metrics[m]["avg_tok"].append(sum(x.total_tokens for x in its) / len(its))

    summary = {
        m: {
            "avg_k": round(float(np.mean(draw_metrics[m]["avg_k"])), 2),
            "avg_tok": round(float(np.mean(draw_metrics[m]["avg_tok"])), 1),
            "acc": round(float(np.mean(draw_metrics[m]["acc"])), 4),
            "aurc": round(float(np.mean(draw_metrics[m]["aurc"])), 5),
            "auroc": round(float(np.mean(draw_metrics[m]["auroc"])), 4) if draw_metrics[m]["auroc"] else None,
        }
        for m in methods
    }

    tgt = "RiCL_Hybrid_Tri_16d"
    refs = [
        f"Homo_{fam_a_label}_K4_SC",
        f"Homo_{fam_b_label}_K4_SC",
        "Hetero_K4_SC",
        "Hetero_K8_SC",
        "Adap2to4to8_Ungated_SC",
        "ESC_W2_Hetero",
        "ASC_p0.90_Hetero",
        "RiCL_Stage0_last",
        "RiCL_Stage2B_ep1",
    ]
    paired = {
        f"vs_{ref}": paired_cluster_bootstrap_delta(
            pooled[ref], pooled[tgt], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        )
        for ref in refs
        if ref in pooled
    }
    pass8 = sum(1 for pid in pids if any(t["correct"] for t in fam_a_by_pid[pid] + fam_b_by_pid[pid])) / len(pids)
    tot_t = sum(tier_counts.values())
    all_tr = [t for pid in pids for t in (fam_a_by_pid[pid] + fam_b_by_pid[pid])]
    trace_cal = {v: _trace_calib(all_tr, wmaps[v]) for v in verifiers}

    return {
        "suite": suite_name,
        "n_problems": len(pids),
        "n_perms": n_perms,
        "n_boot": n_boot,
        "pass_at_8_oracle": round(pass8, 4),
        "tier_distribution": {k: round(v / max(1, tot_t), 4) for k, v in sorted(tier_counts.items())},
        "trace_calibration": trace_cal,
        "methods": summary,
        "paired_bootstrap_vs_v2": paired,
        "_pooled": pooled,
    }


def _eval_p1a_glm_frozen200(n_perms: int, n_boot: int, seed: int) -> dict[str, Any] | None:
    glm_meta_p = PHASE4_DIR / "glm_frozen200_meta.jsonl"
    glm_s0_p = PHASE4_DIR / "glm_frozen200_stage0_scores.jsonl"
    glm_s2b_p = PHASE4_DIR / "glm_frozen200_stage2b_scores.jsonl"
    if not (glm_meta_p.exists() and glm_s0_p.exists() and glm_s2b_p.exists()):
        return None

    ds_meta = [r for r in _load_jsonl(TRACK2_DIR / "prm" / "frozen200_meta.jsonl") if r["cohort"] == "deepseek"]
    glm_meta = _load_jsonl(glm_meta_p)
    combined = ds_meta + glm_meta
    pre_canonicalize_records(combined)

    s0 = {d["trace_key"]: d for d in _load_jsonl(TRACK2_DIR / "prm" / "frozen200_stage0_scores.jsonl")}
    s0.update({d["trace_key"]: d for d in _load_jsonl(glm_s0_p)})
    s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(TRACK2_DIR / "prm" / "frozen200_stage2b_scores.jsonl")}
    s2b.update({d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(glm_s2b_p)})
    s2a = {d["trace_key"]: float(d["stage2a_prob"]) for d in _load_jsonl(TRACK2_DIR / "prm" / "frozen200_stage2a_16d_scores.jsonl")}
    s2a.update(_apply_stage2a_model(glm_meta, s0, PHASE0_DIR / "stage2a_16d_full_model.json"))

    wmaps = {
        v: HybridVerifier(HybridVerifierConfig(mode=m)).score_map(stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b)
        for v, m in (("Stage0_last", "stage0_last"), ("Stage2A_16d", "stage2a"), ("Stage2B_ep1", "stage2b_ep1"), ("Hybrid_Tri_16d", "tri_zero_param"))
    }
    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in combined:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)
    pids = sorted(set(by_c["deepseek"]) & set(by_c["glm5_3"]))
    res = _eval_paired_cohort("glm_frozen200 (DS-v4.1 + GLM-5.3)", pids, by_c["deepseek"], by_c["glm5_3"], "DS", "GLM53", wmaps, n_perms=n_perms, n_boot=n_boot, seed=seed)
    res.pop("_pooled", None)
    return res


def _eval_standard_p4_suite(
    name: str,
    meta_path: Path,
    s0_path: Path,
    s2b_path: Path,
    model_path: Path,
    *,
    gpqa_answer_key: Path | None = None,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any] | None:
    if not (meta_path.exists() and s0_path.exists() and s2b_path.exists()):
        return None
    meta = _load_jsonl(meta_path)
    if gpqa_answer_key is not None:
        _normalize_gpqa_meta(meta, gpqa_answer_key)
    pre_canonicalize_records(meta)

    s0 = {d["trace_key"]: d for d in _load_jsonl(s0_path)}
    s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(s2b_path)}
    s2a = _apply_stage2a_model(meta, s0, model_path)
    wmaps = {
        v: HybridVerifier(HybridVerifierConfig(mode=m)).score_map(stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b)
        for v, m in (("Stage0_last", "stage0_last"), ("Stage2A_16d", "stage2a"), ("Stage2B_ep1", "stage2b_ep1"), ("Hybrid_Tri_16d", "tri_zero_param"))
    }
    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)
    pids = sorted(set(by_c["deepseek"]) & set(by_c["qwen3_8"]))
    res = _eval_paired_cohort(name, pids, by_c["deepseek"], by_c["qwen3_8"], "DS", "Q38", wmaps, n_perms=n_perms, n_boot=n_boot, seed=seed)
    pooled = res.pop("_pooled")

    # Add sub-source split for fresh2025 (AIME 2025 vs HMMT Feb 2025)
    if name.startswith("fresh2025"):
        src_of = {pid: by_c["deepseek"][pid][0]["source"] for pid in pids}
        by_src = {}
        for src in ("aime_2025", "hmmt_2025"):
            idx_list = [i for i, p in enumerate(pids) if src_of[p] == src]
            if not idx_list:
                continue
            sm = {}
            for mn in ("Homo_DS_K4_SC", "Homo_Q38_K4_SC", "Hetero_K8_SC", "ESC_W2_Hetero", "ASC_p0.90_Hetero", "RiCL_Stage0_last", "RiCL_Stage2B_ep1", "RiCL_Hybrid_Tri_16d"):
                its = [pooled[mn][d * len(pids) + i] for d in range(n_perms) for i in idx_list]
                aurcs = [compute_tie_averaged_aurc([pooled[mn][d * len(pids) + i] for i in idx_list]) for d in range(n_perms)]
                sm[mn] = {
                    "n_problems": len(idx_list),
                    "acc": round(sum(1 for x in its if x.has_answer and x.correct) / len(its), 4),
                    "aurc": round(float(np.mean(aurcs)), 5),
                    "avg_tok": round(sum(x.total_tokens for x in its) / len(its), 1),
                }
            by_src[src] = sm
        res["by_source"] = by_src
    return res


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# RiCL-woDAG v2 Phase 4 泛化与鲁棒性验证报告（#60）",
        "",
        f"- 运行耗时：`{report['elapsed_s']}s`",
        "",
    ]

    for key, title in (
        ("p1a_glm_frozen200", "## 1. P1-a 跨模型异构配对扩量（DeepSeek-v4.1-Flash × GLM-5.3-Flash, frozen200）"),
        ("p1b_fresh2025", "## 2. P1-b 时序防污染竞赛集外推（AIME 2025 + HMMT Feb 2025, 严格使用 no-AIME2025 权重）"),
        ("p1c_gpqa_diamond", "## 3. P1-c 跨学科长链科学推理压力测试（GPQA-Diamond N=198, 非数学边界验证）"),
    ):
        d = report.get(key)
        lines.append(title)
        lines.append("")
        if d is None:
            lines.extend(["- *暂未采集或未打分，跳过。*", ""])
            continue
        lines.extend(
            [
                f"- 样本量：`N={d['n_problems']}`, Oracle Pass@8=`{d['pass_at_8_oracle']:.4f}`, 路由分布=`{d['tier_distribution']}`",
                "",
                "| 方法 | Avg K | Avg Tokens | Acc | AURC | AUROC |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m, md in d["methods"].items():
            lines.append(f"| `{m}` | {md['avg_k']:.2f} | {md['avg_tok']:,.1f} | {md['acc']:.4f} | {md['aurc']:.5f} | {md['auroc']} |")
        lines.extend(["", "### 配对 Bootstrap 检验（`RiCL_Hybrid_Tri_16d` minus Baseline）", "", "| 对照基线 | ΔAcc (p) | ΔAURC (p) | ΔTokens |", "|---|---|---|---|"])
        for ck, pb in d["paired_bootstrap_vs_v2"].items():
            lines.append(
                f"| `{ck}` | {pb['acc']['diff_B_minus_A']*100:+.2f}pp (`{pb['acc']['p_value_display']}`) | {pb['aurc']['diff_B_minus_A']:+.5f} (`{pb['aurc']['p_value_display']}`) | {pb['tokens']['diff_B_minus_A']:+,.1f} |"
            )
        if "by_source" in d:
            lines.extend(["", "### `fresh2025` 子集拆解（AIME 2025 vs HMMT Feb 2025）", "", "| 子集 | Homo Q38 Acc/Tok | Hetero K8 Acc/Tok | RiCL_Stage2B Acc/Tok | RiCL_Tri Acc/Tok |", "|---|---|---|---|---|"])
            for src, sm in d["by_source"].items():
                lines.append(
                    f"| `{src}` ({sm['Homo_Q38_K4_SC']['n_problems']}) | "
                    f"{sm['Homo_Q38_K4_SC']['acc']:.4f} / {sm['Homo_Q38_K4_SC']['avg_tok']:,.0f} | "
                    f"{sm['Hetero_K8_SC']['acc']:.4f} / {sm['Hetero_K8_SC']['avg_tok']:,.0f} | "
                    f"{sm['RiCL_Stage2B_ep1']['acc']:.4f} / {sm['RiCL_Stage2B_ep1']['avg_tok']:,.0f} | "
                    f"**{sm['RiCL_Hybrid_Tri_16d']['acc']:.4f} / {sm['RiCL_Hybrid_Tri_16d']['avg_tok']:,.0f}** |"
                )
        lines.append("")

    p2_alt = report.get("p2_cross_arch_llama31_summary")
    lines.extend(["## 4. P2 跨架构 Verifier-Agnostic 验证（`RLHFlow/Llama3.1-8B-PRM-Deepseek-Data`）", ""])
    if p2_alt:
        p1t = p2_alt["protocol1_beyondaime_blind"]["Llama3.1_8B_PRM"]
        f2m = p2_alt["frozen200_routing_summary"]
        lines.extend(
            [
                f"- Protocol 1 盲测 (`beyondaime`, N=1,167): `Stage0_last` AUROC=`{p1t['Stage0_last']['auroc']:.4f}` → `Stage2A_16d`=`{p1t['Stage2A_16d']['auroc']:.4f}` → **`Stage2B_ep1`=`{p1t['Stage2B_ep1']['auroc']:.4f}`**, `Hybrid_Tri_16d` Pairwise Acc=`{p1t['Hybrid_Tri_16d']['pairwise_acc']:.4f}`。",
                f"- `frozen200` 盲测 (N=200): `RiCL_Llama_Hybrid_Tri_16d` (`Acc={f2m['RiCL_Llama_Hybrid_Tri_16d']['acc']:.4f}, AURC={f2m['RiCL_Llama_Hybrid_Tri_16d']['aurc']:.5f}, AvgTok={f2m['RiCL_Llama_Hybrid_Tri_16d']['avg_tok']:,.1f}`)，详细见 [`ALT_PRM_VERIFIER_AGNOSTIC_REPORT.md`](alt_prm/ALT_PRM_VERIFIER_AGNOSTIC_REPORT.md)。",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiCL-woDAG v2 Phase 4 (#60) generalization suite.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    p1a = _eval_p1a_glm_frozen200(args.n_perms, args.n_boot, args.seed)
    p1b = _eval_standard_p4_suite(
        "fresh2025 (AIME2025 + HMMT2025, anti-contamination)",
        PHASE4_DIR / "fresh2025_meta.jsonl",
        PHASE4_DIR / "fresh2025_stage0_scores.jsonl",
        PHASE4_DIR / "fresh2025_stage2b_scores.jsonl",
        PHASE0_DIR / "stage2a_16d_no_aime2025_model.json",
        n_perms=args.n_perms,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    p1c = _eval_standard_p4_suite(
        "gpqa_diamond (Cross-domain science N=198)",
        PHASE4_DIR / "gpqa_diamond_meta.jsonl",
        PHASE4_DIR / "gpqa_diamond_stage0_scores.jsonl",
        PHASE4_DIR / "gpqa_diamond_stage2b_scores.jsonl",
        PHASE0_DIR / "stage2a_16d_full_model.json",
        gpqa_answer_key=PHASE4_DIR / "gpqa_diamond" / "dataset" / "answer_key.jsonl",
        n_perms=args.n_perms,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    p2_path = PHASE2_DIR / "phase2_7b_judge_and_alt_prm_report.json"
    p2_alt = json.loads(p2_path.read_text(encoding="utf-8"))["part_b_llama_alt_prm"] if p2_path.exists() else None

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "p1a_glm_frozen200": p1a,
        "p1b_fresh2025": p1b,
        "p1c_gpqa_diamond": p1c,
        "p2_cross_arch_llama31_summary": p2_alt,
    }
    (PHASE4_DIR / "phase4_generalization_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (PHASE4_DIR / "PHASE4_GENERALIZATION_REPORT.md").write_text(_render_md(report), encoding="utf-8")
    print(f"[phase4] wrote report in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
