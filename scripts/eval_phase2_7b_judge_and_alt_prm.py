"""Phase 2 (#58) & Phase 4 P2 (#60) evaluation:
Part A: Qwen2.5-Math-7B-Instruct zero-shot Judge vs Qwen2.5-Math-PRM-7B (Stage0/2A/2B/Tri) on frozen200.
Part B: Cross-architecture Verifier-Agnostic validation (RLHFlow/Llama3.1-8B-PRM-Deepseek-Data vs Qwen2.5-Math-PRM-7B)
        on Protocol 1 blind beyondaime (1,167 traces) and Track 2 frozen200 (N=200, 1,563 traces).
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
import time
from pathlib import Path
from typing import Any

import numpy as np

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.wodag_v2 import (
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    compute_decoupled_confidence,
    compute_tie_averaged_aurc,
    extract_step_features,
    fit_balanced_l2_logreg,
    paired_cluster_bootstrap_delta,
    pre_canonicalize_records,
    predict_logreg,
    route_hetero_problem,
)

GATE0A_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\gate0a_autodl")
STAGE2_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\stage2_prm")
PHASE0_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase0")
TRACK2_PRM_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_track2\prm")
PHASE2_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase2")
ALT_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase4\alt_prm")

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


def _trace_metrics(records: list[dict[str, Any]], scores: dict[str, float], n_bins: int = 10) -> dict[str, Any]:
    probs = [float(scores[r["trace_key"]]) for r in records]
    labels = [1 if r["correct"] else 0 for r in records]
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for bi in range(n_bins):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        mask = (p >= lo) & (p <= hi) if bi == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    au = compute_auroc(p.tolist(), [0 if yi == 1 else 1 for yi in labels])

    # Within-problem pairwise ranking accuracy
    by_cp: dict[tuple[str, str], list[tuple[bool, float]]] = collections.defaultdict(list)
    for r, sc in zip(records, probs):
        by_cp[(str(r["cohort"]), str(r["problem_id"]))].append((bool(r["correct"]), sc))
    pw_wins = 0.0
    pw_tot = 0
    for items in by_cp.values():
        pos = [sc for ok, sc in items if ok]
        neg = [sc for ok, sc in items if not ok]
        for sp in pos:
            for sn in neg:
                pw_tot += 1
                if sp > sn:
                    pw_wins += 1.0
                elif sp == sn:
                    pw_wins += 0.5
    return {
        "n": n,
        "auroc": round(float(au), 4) if au is not None else None,
        "pairwise_n": pw_tot,
        "pairwise_acc": round(pw_wins / max(1, pw_tot), 4) if pw_tot else None,
        "ece": round(ece, 5),
        "brier": round(brier, 5),
    }


def _eval_routing_suite(
    pids: list[str],
    ds_by_pid: dict[str, list[dict[str, Any]]],
    q38_by_pid: dict[str, list[dict[str, Any]]],
    verif_maps: dict[str, dict[str, float]],
    *,
    n_perms: int = 100,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    methods = ["Homo_DS_K4_SC", "Homo_Q38_K4_SC", "Hetero_K8_SC", "Adap2to4to8_Ungated_SC"]
    for v in verif_maps:
        methods.extend([f"Homo_Q38_K4+{v}", f"Hetero_K8+{v}", f"RiCL_{v}"])

    pooled: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    draw_metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in methods}
    tier_counts: dict[str, dict[str, int]] = {v: collections.Counter() for v in verif_maps}

    rng = random.Random(seed)
    cfg_ung = RoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, conf_rule="CARE", lam=0.5)

    for _ in range(n_perms):
        per_draw: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
        per_k: dict[str, list[int]] = {m: [] for m in methods}
        for pid in pids:
            a_tr = list(ds_by_pid[pid])
            b_tr = list(q38_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])

            def _push(mname: str, trs: list[dict[str, Any]], has_ans: bool, corr: bool, conf: float, k_used: int, tok: int | None = None) -> None:
                ttok = sum(int(t["total_tokens"]) for t in trs) if tok is None else tok
                it = TrustworthyItem(pid, gid, mname, has_ans, corr, conf, ttok)
                per_draw[mname].append(it)
                pooled[mname].append(it)
                per_k[mname].append(k_used)

            for mname, trs in (("Homo_DS_K4_SC", a_k4), ("Homo_Q38_K4_SC", b_k4), ("Hetero_K8_SC", a_k4 + b_k4)):
                rc, cc = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
                _push(mname, trs, rc["majority_answer"] is not None, bool(rc["majority_correct"]), cc, len(trs))

            ung = route_hetero_problem(a_k4, b_k4, lambda t: 1.0 if not t.get("skip_prm") else 0.0, cfg_ung)
            _push("Adap2to4to8_Ungated_SC", [], ung.has_answer, ung.correct, ung.confidence, ung.k_used, ung.total_tokens)

            for v, wm in verif_maps.items():
                sfn = lambda t, _wm=wm: 0.0 if t.get("skip_prm") else float(_wm.get(str(t["trace_key"]), 0.0))
                for mname, trs in ((f"Homo_Q38_K4+{v}", b_k4), (f"Hetero_K8+{v}", a_k4 + b_k4)):
                    rv, cv = compute_decoupled_confidence(trs, [sfn(t) for t in trs], rule="WinSum_over_K", lam=0.5)
                    _push(mname, trs, rv["majority_answer"] is not None, bool(rv["majority_correct"]), cv, len(trs))
                vr = route_hetero_problem(a_k4, b_k4, sfn, LOCKED_ROUTING)
                tier_counts[v][f"Tier_{vr.exit_tier}"] += 1
                _push(f"RiCL_{v}", [], vr.has_answer, vr.correct, vr.confidence, vr.k_used, vr.total_tokens)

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

    tier_dist = {
        v: {k: round(c / max(1, sum(cnt.values())), 4) for k, c in sorted(cnt.items())}
        for v, cnt in tier_counts.items()
    }
    return {"methods": summary, "pooled": pooled, "tier_dist": tier_dist}


def run_part_a_qwen7b_judge(n_perms: int = 100, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    meta = _load_jsonl(TRACK2_PRM_DIR / "frozen200_meta.jsonl")
    pre_canonicalize_records(meta)
    valid_meta = [r for r in meta if not r["skip_prm"]]

    s0_rows = _load_jsonl(TRACK2_PRM_DIR / "frozen200_stage0_scores.jsonl")
    s0 = {d["trace_key"]: d for d in s0_rows}
    s2a = {d["trace_key"]: float(d["stage2a_prob"]) for d in _load_jsonl(TRACK2_PRM_DIR / "frozen200_stage2a_16d_scores.jsonl")}
    s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(TRACK2_PRM_DIR / "frozen200_stage2b_scores.jsonl")}
    j_rows = _load_jsonl(PHASE2_DIR / "frozen200_qwen7b_judge_scores.jsonl")
    j_map = {d["trace_key"]: float(d["judge_prob"]) for d in j_rows}
    j_timing = json.loads((PHASE2_DIR / "frozen200_qwen7b_judge_timing.json").read_text(encoding="utf-8"))

    vmaps = {
        "Stage0_last": HybridVerifier(HybridVerifierConfig(mode="stage0_last")).score_map(stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b),
        "Stage2B_ep1": HybridVerifier(HybridVerifierConfig(mode="stage2b_ep1")).score_map(stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b),
        "Hybrid_Tri_16d": HybridVerifier(HybridVerifierConfig(mode="tri_zero_param")).score_map(stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b),
        "Qwen7B_Judge": j_map,
    }

    mimo_p = PHASE2_DIR / "mimo_judge_frozen200.jsonl"
    mimo_stats: dict[str, Any] | None = None
    if mimo_p.exists():
        mimo_by_tk = {str(d["trace_key"]): d for d in _load_jsonl(mimo_p)}
        vmaps["MiMo_API_Judge"] = {
            str(r["trace_key"]): float(mimo_by_tk[str(r["trace_key"])]["judge_prob"])
            if str(r["trace_key"]) in mimo_by_tk
            else 0.5
            for r in valid_meta
        }
        m_vals = list(mimo_by_tk.values())
        m_n = len(m_vals)
        m_parsed = sum(1 for d in m_vals if d.get("parsed_ok"))
        m_tot_ptok = sum(int(d.get("prompt_tokens") or 0) for d in m_vals)
        m_tot_otok = sum(int(d.get("output_tokens") or 0) for d in m_vals)
        mimo_stats = {
            "n_total": m_n,
            "parsed_ok_count": m_parsed,
            "parsed_ok_rate": round(m_parsed / max(1, m_n), 4),
            "yes_count": sum(1 for d in m_vals if d.get("verdict") == "yes"),
            "no_count": sum(1 for d in m_vals if d.get("verdict") == "no"),
            "mean_latency_s": round(sum(float(d.get("latency_s") or 0.0) for d in m_vals) / max(1, m_n), 3),
            "total_prompt_tokens": m_tot_ptok,
            "total_output_tokens": m_tot_otok,
            "mean_prompt_tokens": round(m_tot_ptok / max(1, m_n), 1),
            "mean_output_tokens": round(m_tot_otok / max(1, m_n), 1),
        }

    trace_metrics = {k: _trace_metrics(valid_meta, wm) for k, wm in vmaps.items()}

    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)
    pids = sorted(set(by_c["deepseek"]) & set(by_c["qwen3_8"]))

    suite = _eval_routing_suite(pids, by_c["deepseek"], by_c["qwen3_8"], vmaps, n_perms=n_perms, n_boot=n_boot, seed=seed)
    pooled = suite.pop("pooled")
    paired = {
        "Hybrid_Tri_16d_vs_Qwen7B_Judge": paired_cluster_bootstrap_delta(
            pooled["RiCL_Qwen7B_Judge"], pooled["RiCL_Hybrid_Tri_16d"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
        "Stage2B_ep1_vs_Qwen7B_Judge": paired_cluster_bootstrap_delta(
            pooled["RiCL_Qwen7B_Judge"], pooled["RiCL_Stage2B_ep1"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
        "RiCL_Qwen7B_Judge_vs_Homo_Q38_K4_SC": paired_cluster_bootstrap_delta(
            pooled["Homo_Q38_K4_SC"], pooled["RiCL_Qwen7B_Judge"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
    }
    if "MiMo_API_Judge" in vmaps:
        paired.update(
            {
                "Hybrid_Tri_16d_vs_MiMo_API_Judge": paired_cluster_bootstrap_delta(
                    pooled["RiCL_MiMo_API_Judge"], pooled["RiCL_Hybrid_Tri_16d"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
                ),
                "Stage2B_ep1_vs_MiMo_API_Judge": paired_cluster_bootstrap_delta(
                    pooled["RiCL_MiMo_API_Judge"], pooled["RiCL_Stage2B_ep1"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
                ),
                "RiCL_MiMo_API_Judge_vs_Homo_Q38_K4_SC": paired_cluster_bootstrap_delta(
                    pooled["Homo_Q38_K4_SC"], pooled["RiCL_MiMo_API_Judge"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
                ),
            }
        )
    return {
        "judge_timing": j_timing,
        "mimo_stats": mimo_stats,
        "trace_metrics": trace_metrics,
        "routing_summary": suite["methods"],
        "tier_dist": suite["tier_dist"],
        "paired_bootstrap": paired,
    }


def run_part_b_llama_alt_prm(n_perms: int = 100, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    # 1) Protocol 1 comparison on Track 1 blind beyondaime (1,167 traces)
    t1_meta = _load_jsonl(GATE0A_DIR / "gate0a_meta.jsonl")
    valid_t1 = [r for r in t1_meta if not r["skip_prm"]]
    alt_s0_t1 = {d["trace_key"]: d for d in _load_jsonl(ALT_DIR / "alt_prm_track1_stage0.jsonl")}
    alt_s2b_p1 = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(ALT_DIR / "alt_prm_protocol1_stage2b.jsonl")}

    feats_t1 = extract_step_features(valid_t1, alt_s0_t1)
    y_t1 = np.asarray([1 if r["correct"] else 0 for r in valid_t1], dtype=np.int32)
    src_t1 = np.asarray([r["source"] for r in valid_t1])
    tr_m = src_t1 != "beyondaime"
    te_m = src_t1 == "beyondaime"
    mu_p1, sd_p1, w_p1, b_p1 = fit_balanced_l2_logreg(feats_t1.matrix[tr_m], y_t1[tr_m], c_reg=0.2)
    p1_s2a_preds = predict_logreg(feats_t1.matrix[te_m], mu_p1, sd_p1, w_p1, b_p1)
    te_rows = [r for r, m in zip(valid_t1, te_m) if m]
    alt_s2a_p1 = {r["trace_key"]: float(p) for r, p in zip(te_rows, p1_s2a_preds)}
    alt_s0_p1_map = {r["trace_key"]: float(alt_s0_t1[r["trace_key"]]["prm_last"]) for r in te_rows}
    alt_tri_p1 = {
        tk: (alt_s0_p1_map[tk] + alt_s2a_p1[tk] + alt_s2b_p1[tk]) / 3.0 for tk in alt_s2b_p1
    }

    # Load Qwen2.5-Math-PRM-7B Protocol 1 scores for side-by-side comparison
    qw_s0 = {d["trace_key"]: d for d in _load_jsonl(GATE0A_DIR / "gate0a_scores.jsonl")}
    qw_s2a_p1 = {d["trace_key"]: float(d["stage2a_proto1_prob"]) for d in _load_jsonl(PHASE0_DIR / "stage2a_16d_protocol1_scores.jsonl")}
    qw_s2b_p1 = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(STAGE2_DIR / "stage2b_protocol1_scores.jsonl")}
    qw_s0_p1_map = {r["trace_key"]: float(qw_s0[r["trace_key"]]["prm_last"]) for r in te_rows}
    qw_tri_p1 = {tk: (qw_s0_p1_map[tk] + qw_s2a_p1[tk] + qw_s2b_p1[tk]) / 3.0 for tk in qw_s2b_p1}

    proto1_table = {
        "Llama3.1_8B_PRM": {
            "Stage0_last": _trace_metrics(te_rows, alt_s0_p1_map),
            "Stage2A_16d": _trace_metrics(te_rows, alt_s2a_p1),
            "Stage2B_ep1": _trace_metrics(te_rows, alt_s2b_p1),
            "Hybrid_Tri_16d": _trace_metrics(te_rows, alt_tri_p1),
        },
        "Qwen2.5_Math_PRM_7B": {
            "Stage0_last": _trace_metrics(te_rows, qw_s0_p1_map),
            "Stage2A_16d": _trace_metrics(te_rows, qw_s2a_p1),
            "Stage2B_ep1": _trace_metrics(te_rows, qw_s2b_p1),
            "Hybrid_Tri_16d": _trace_metrics(te_rows, qw_tri_p1),
        },
    }

    # 2) Frozen200 blind routing using Llama3.1-8B-PRM (Stage 2A fitted on full Track 1 alt_prm_track1_stage0)
    mu_full, sd_full, w_full, b_full = fit_balanced_l2_logreg(feats_t1.matrix, y_t1, c_reg=0.2)
    f2_meta = _load_jsonl(TRACK2_PRM_DIR / "frozen200_meta.jsonl")
    pre_canonicalize_records(f2_meta)
    valid_f2 = [r for r in f2_meta if not r["skip_prm"]]
    alt_s0_f2 = {d["trace_key"]: d for d in _load_jsonl(ALT_DIR / "alt_prm_frozen200_stage0.jsonl")}
    alt_s2b_f2 = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(ALT_DIR / "alt_prm_frozen200_stage2b.jsonl")}

    feats_f2 = extract_step_features(valid_f2, alt_s0_f2)
    f2_s2a_preds = predict_logreg(feats_f2.matrix, mu_full, sd_full, w_full, b_full)
    alt_s2a_f2 = {tk: float(p) for tk, p in zip(feats_f2.trace_keys, f2_s2a_preds)}

    vmaps_f2 = {
        "Llama_Stage0_last": HybridVerifier(HybridVerifierConfig(mode="stage0_last")).score_map(
            stage0_scores=alt_s0_f2, stage2a_probs=alt_s2a_f2, stage2b_probs=alt_s2b_f2
        ),
        "Llama_Stage2A_16d": HybridVerifier(HybridVerifierConfig(mode="stage2a")).score_map(
            stage0_scores=alt_s0_f2, stage2a_probs=alt_s2a_f2, stage2b_probs=alt_s2b_f2
        ),
        "Llama_Stage2B_ep1": HybridVerifier(HybridVerifierConfig(mode="stage2b_ep1")).score_map(
            stage0_scores=alt_s0_f2, stage2a_probs=alt_s2a_f2, stage2b_probs=alt_s2b_f2
        ),
        "Llama_Hybrid_Tri_16d": HybridVerifier(HybridVerifierConfig(mode="tri_zero_param")).score_map(
            stage0_scores=alt_s0_f2, stage2a_probs=alt_s2a_f2, stage2b_probs=alt_s2b_f2
        ),
    }
    f2_trace_metrics = {k: _trace_metrics(valid_f2, wm) for k, wm in vmaps_f2.items()}

    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in f2_meta:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)
    pids = sorted(set(by_c["deepseek"]) & set(by_c["qwen3_8"]))

    suite = _eval_routing_suite(pids, by_c["deepseek"], by_c["qwen3_8"], vmaps_f2, n_perms=n_perms, n_boot=n_boot, seed=seed)
    pooled = suite.pop("pooled")
    paired = {
        "Llama_Tri_vs_Homo_Q38_K4_SC": paired_cluster_bootstrap_delta(
            pooled["Homo_Q38_K4_SC"], pooled["RiCL_Llama_Hybrid_Tri_16d"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
        "Llama_Tri_vs_Hetero_K8_SC": paired_cluster_bootstrap_delta(
            pooled["Hetero_K8_SC"], pooled["RiCL_Llama_Hybrid_Tri_16d"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
        "Llama_Tri_vs_Ungated_SC": paired_cluster_bootstrap_delta(
            pooled["Adap2to4to8_Ungated_SC"], pooled["RiCL_Llama_Hybrid_Tri_16d"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
        "Llama_Stage2B_vs_Llama_Stage0": paired_cluster_bootstrap_delta(
            pooled["RiCL_Llama_Stage0_last"], pooled["RiCL_Llama_Stage2B_ep1"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
    }

    return {
        "protocol1_beyondaime_blind": proto1_table,
        "frozen200_trace_metrics": f2_trace_metrics,
        "frozen200_routing_summary": suite["methods"],
        "frozen200_tier_dist": suite["tier_dist"],
        "frozen200_paired_bootstrap": paired,
    }


def _render_md(report: dict[str, Any]) -> str:
    pa = report["part_a_qwen7b_judge"]
    pb = report["part_b_llama_alt_prm"]
    p1 = pb["protocol1_beyondaime_blind"]

    lines = [
        "# Phase 2 同尺寸 7B 开源裁判对照与 Phase 4 跨架构 PRM 非绑定验证报告",
        "",
        f"- 耗时：`{report['elapsed_s']}s`",
        "",
        "## Part A：同尺寸 7B 开源裁判（`Qwen2.5-Math-7B-Instruct`）与 API Judge（`MiMo-v2.6-Flash`）vs PRM 验证器（`frozen200`, `N=200`）",
        "",
        f"- 7B Judge 实测单条延迟：mean `{pa['judge_timing']['mean_ms']} ms`（P50 `{pa['judge_timing']['p50_ms']} ms` / P95 `{pa['judge_timing']['p95_ms']} ms`）",
    ]
    ms = pa.get("mimo_stats")
    if ms:
        lines.append(
            f"- `MiMo-v2.6-Flash` API Judge：`{ms['n_total']}` 条（解析率 `{ms['parsed_ok_rate']*100:.2f}%`, yes={ms['yes_count']}, no={ms['no_count']}），"
            f"mean latency `{ms['mean_latency_s']}s`，总消耗 `{ms['total_prompt_tokens']:,}` prompt + `{ms['total_output_tokens']:,}` output tokens"
            f"（均 `{ms['mean_prompt_tokens']:.1f}` + `{ms['mean_output_tokens']:.1f}` tok/trace）"
        )
    lines.extend(
        [
            "",
            "### 单轨迹判别与校准质量（1,563 条）",
            "",
            "| 验证器 | AUROC (↑) | Pairwise Acc (↑) | 10-bin ECE (↓) | Brier (↓) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k in ("Qwen7B_Judge", "MiMo_API_Judge", "Stage0_last", "Stage2B_ep1", "Hybrid_Tri_16d"):
        if k not in pa["trace_metrics"]:
            continue
        d = pa["trace_metrics"][k]
        lines.append(f"| `{k}` | {d['auroc']:.4f} | {d['pairwise_acc']:.4f} | {d['ece']:.5f} | {d['brier']:.5f} |")

    lines.extend(["", "### 接入相同 `2→4→8` 异构路由与固定池性能对照", "", "| 方法 | Avg K | Avg Tok | Acc | AURC (↓) | AUROC (↑) |", "|---|---:|---:|---:|---:|---:|"])
    route_order = (
        "Homo_Q38_K4_SC",
        "Hetero_K8_SC",
        "Adap2to4to8_Ungated_SC",
        "Homo_Q38_K4+Qwen7B_Judge",
        "Hetero_K8+Qwen7B_Judge",
        "RiCL_Qwen7B_Judge",
        "Homo_Q38_K4+MiMo_API_Judge",
        "Hetero_K8+MiMo_API_Judge",
        "RiCL_MiMo_API_Judge",
        "RiCL_Stage0_last",
        "RiCL_Stage2B_ep1",
        "RiCL_Hybrid_Tri_16d",
    )
    for m in route_order:
        if m not in pa["routing_summary"]:
            continue
        d = pa["routing_summary"][m]
        lines.append(f"| `{m}` | {d['avg_k']:.2f} | {d['avg_tok']:,.1f} | {d['acc']:.4f} | {d['aurc']:.5f} | {d['auroc']} |")

    lines.extend(["", "### Part A 配对 Bootstrap 检验", "", "| 对比 | ΔAcc (p) | ΔAURC (p) | ΔTokens |", "|---|---|---|---|"])
    for k, d in pa["paired_bootstrap"].items():
        lines.append(f"| `{k}` | {d['acc']['diff_B_minus_A']*100:+.2f}pp (`{d['acc']['p_value_display']}`) | {d['aurc']['diff_B_minus_A']:+.5f} (`{d['aurc']['p_value_display']}`) | {d['tokens']['diff_B_minus_A']:+,.1f} |")

    lines.extend(
        [
            "",
            "## Part B：Phase 4 P2 跨架构非绑定验证（`RLHFlow/Llama3.1-8B-PRM-Deepseek-Data` vs `Qwen2.5-Math-PRM-7B`）",
            "",
            "### Protocol 1（`train != beyondaime` 1,594 条训，盲测 `beyondaime` 1,167 条）",
            "",
            "| 底座架构 | 方法阶段 | AUROC | Pairwise Acc | ECE | Brier |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for arch in ("Llama3.1_8B_PRM", "Qwen2.5_Math_PRM_7B"):
        for st in ("Stage0_last", "Stage2A_16d", "Stage2B_ep1", "Hybrid_Tri_16d"):
            d = p1[arch][st]
            lines.append(f"| `{arch}` | `{st}` | {d['auroc']:.4f} | {d['pairwise_acc']:.4f} | {d['ece']:.5f} | {d['brier']:.5f} |")

    lines.extend(["", "### `frozen200`（N=200，Llama-3.1-8B 跨架构 1-epoch LoRA 盲测路由表现）", "", "| 方法 | Avg K | Avg Tok | Acc | AURC | AUROC |", "|---|---:|---:|---:|---:|---:|"])
    for m in ("Homo_Q38_K4_SC", "Hetero_K8_SC", "Adap2to4to8_Ungated_SC", "RiCL_Llama_Stage0_last", "RiCL_Llama_Stage2A_16d", "RiCL_Llama_Stage2B_ep1", "RiCL_Llama_Hybrid_Tri_16d"):
        d = pb["frozen200_routing_summary"][m]
        lines.append(f"| `{m}` | {d['avg_k']:.2f} | {d['avg_tok']:,.1f} | {d['acc']:.4f} | {d['aurc']:.5f} | {d['auroc']} |")

    lines.extend(["", "### Part B `frozen200` 配对 Bootstrap 检验", "", "| 对比 | ΔAcc (p) | ΔAURC (p) | ΔTokens |", "|---|---|---|---|"])
    for k, d in pb["frozen200_paired_bootstrap"].items():
        lines.append(f"| `{k}` | {d['acc']['diff_B_minus_A']*100:+.2f}pp (`{d['acc']['p_value_display']}`) | {d['aurc']['diff_B_minus_A']:+.5f} (`{d['aurc']['p_value_display']}`) | {d['tokens']['diff_B_minus_A']:+,.1f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 7B Judge (Phase 2) & Llama3.1-8B-PRM (Phase 4 P2).")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    part_a = run_part_a_qwen7b_judge(n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    part_b = run_part_b_llama_alt_prm(n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "part_a_qwen7b_judge": part_a,
        "part_b_llama_alt_prm": part_b,
    }
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    ALT_DIR.mkdir(parents=True, exist_ok=True)
    md_text = _render_md(report)
    (PHASE2_DIR / "phase2_7b_judge_and_alt_prm_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (PHASE2_DIR / "PHASE2_7B_JUDGE_AND_ALT_PRM_REPORT.md").write_text(md_text, encoding="utf-8")
    (ALT_DIR / "ALT_PRM_VERIFIER_AGNOSTIC_REPORT.md").write_text(md_text, encoding="utf-8")
    print(f"[eval-p2-alt] DONE in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
