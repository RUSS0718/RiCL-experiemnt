"""WP-17 Merged B3 + D3 Live Suffix Resampling & Variance Decomposition.

Fixes cached K=4 prefixes ([DS0, Q0, DS1, Q1]) for:
  - B3 high-disagreement boundary candidates (ABSTAIN at K=4, 0.35 <= s4 < tau, distinct4 >= 2)
  - D3 matched-prefix divergent pairs (similar s4 & agree_k2, opposite K=8 outcomes)
Samples R=2 independent fresh 4-trace suffixes (K=4..7: 2 DeepSeek-v4.1 + 2 Qwen3.8-Flash)
via AigcPro + 8-key Sophnet, scores them via live A100 BF16 /score, and performs ANOVA / OOS
variance decomposition separating intrinsic suffix stochasticity from missing-feature signal.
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
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.pact import compute_tpcs_support
from scripts.run_pact_b3_batch_throughput import _clip01, _SafeHttpPrmClient
from scripts.run_pact_b3_v3_randomized_live import _generate_tracked_trace, _TelemetrySSEClient
from scripts.wp17_common import (
    WP17_OUT_ROOT,
    configure_wp17_providers,
    load_jsonl,
    write_jsonl,
)

OUT_DIR = WP17_OUT_ROOT / "live_b3d3_resample"
SCRATCH_EP = Path(r"C:\Users\CQX\.gemini\antigravity\brain\033213e2-0340-4863-9c67-3bea082e48c2\scratch\prm_endpoint.json")

COHORT_FILES: dict[str, dict[str, Path]] = {
    "P1_Blind120": {
        "problems": REPO_ROOT / "results" / "pact_p1_blind120" / "dataset" / "problems.jsonl",
        "key": REPO_ROOT / "results" / "pact_p1_blind120" / "dataset" / "answer_key.jsonl",
        "ds_traces": REPO_ROOT / "results" / "pact_p1_blind120" / "pools" / "deepseek-v4_1-flash-1017" / "traces.jsonl",
        "qw_traces": REPO_ROOT / "results" / "pact_p1_blind120" / "pools" / "qwen3_8-flash" / "traces.jsonl",
        "scores": REPO_ROOT / "results" / "pact_p1_blind120" / "scores" / "blind120_stage2b_scores.jsonl",
    },
    "B1_New140": {
        "problems": REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_problems.jsonl",
        "key": REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_answer_key.jsonl",
        "ds_traces": REPO_ROOT / "results" / "pact_b1_blind260" / "pools" / "deepseek-v4_1-flash-1017" / "traces.jsonl",
        "qw_traces": REPO_ROOT / "results" / "pact_b1_blind260" / "pools" / "qwen3_8-flash" / "traces.jsonl",
        "scores": REPO_ROOT / "results" / "pact_b1_blind260" / "scores" / "new140_stage2b_scores.jsonl",
    },
}


def resolve_prm_endpoint(url_arg: str = "", token_arg: str = "") -> tuple[str, str]:
    """Resolve live Colab PRM tunnel URL and bearer token."""
    url = url_arg.strip() or os.environ.get("COLAB_PRM_URL", "").strip()
    tok = token_arg.strip() or os.environ.get("PRM_AUTH_TOKEN", "").strip()
    if (not url or not tok) and SCRATCH_EP.is_file():
        ep = json.loads(SCRATCH_EP.read_text(encoding="utf-8"))
        url = url or str(ep.get("url", "")).strip()
        tok = tok or str(ep.get("token", "")).strip()
    if not url:
        raise RuntimeError("Missing PRM endpoint URL (--prm-url / COLAB_PRM_URL / scratch prm_endpoint.json)")
    return url.rstrip("/"), tok


def load_b3d3_targets_and_cache() -> dict[str, Any]:
    """Load union of B3 boundary problems and D3 matched pairs with cached K=4 prefixes & rep=0 suffixes."""
    db = json.loads((WP17_OUT_ROOT / "dir_b" / "dir_b_report.json").read_text(encoding="utf-8"))
    dd = json.loads((WP17_OUT_ROOT / "dir_d" / "dir_d_report.json").read_text(encoding="utf-8"))
    b3_list = list(db["marginal_continuation_gain"]["high_disagreement_suffix_candidates_sample"])
    d3_pairs = list(dd["ablation_and_ood"]["matched_divergent_pairs_sample"])

    b3_set = {(r["cohort"], str(r["problem_id"])) for r in b3_list}
    d3_set: set[tuple[str, str]] = set()
    for p in d3_pairs:
        d3_set.add((p["cohort"], str(p["pos_pid"])))
        d3_set.add((p["cohort"], str(p["neg_pid"])))
    targets = sorted(b3_set | d3_set)

    # Load datasets & cached traces/scores per cohort
    probs_map: dict[tuple[str, str], CareProblem] = {}
    cached_prefix: dict[tuple[str, str], list[dict[str, Any]]] = {}
    cached_suf0: dict[tuple[str, str], list[dict[str, Any]]] = {}
    cached_scores: dict[tuple[str, str], dict[str, float]] = {}

    for cname, paths in COHORT_FILES.items():
        needed = {pid for coh, pid in targets if coh == cname}
        if not needed:
            continue
        kmap = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(paths["key"])}
        for r in load_jsonl(paths["problems"]):
            pid = str(r["problem_id"])
            if pid in needed:
                probs_map[(cname, pid)] = CareProblem(
                    problem_id=pid,
                    question_group_id=str(r.get("question_group_id") or pid),
                    source=str(r.get("source") or cname),
                    difficulty_tag=str(r.get("difficulty_tag") or r.get("source") or cname),
                    split=cname,
                    problem=str(r["problem"]),
                    reference_answer=kmap[pid],
                )
        ds_by = collections.defaultdict(list)
        for tr in load_jsonl(paths["ds_traces"]):
            if str(tr["problem_id"]) in needed:
                ds_by[str(tr["problem_id"])].append(tr)
        qw_by = collections.defaultdict(list)
        for tr in load_jsonl(paths["qw_traces"]):
            if str(tr["problem_id"]) in needed:
                qw_by[str(tr["problem_id"])].append(tr)
        smap: dict[str, dict[int, float]] = collections.defaultdict(dict)
        # Format in stage2b_scores.jsonl: trace_key = "deepseek|<pid>|<idx>" or "qwen3_8|<pid>|<idx>"
        raw_sc: dict[str, float] = {}
        for sr in load_jsonl(paths["scores"]):
            raw_sc[str(sr["trace_key"])] = 0.0 if sr.get("skipped") else _clip01(sr.get("ep1_prob", 0.0))

        for pid in needed:
            ds_s = sorted(ds_by[pid], key=lambda x: int(x["sample_idx"]))[:4]
            qw_s = sorted(qw_by[pid], key=lambda x: int(x["sample_idx"]))[:4]
            if len(ds_s) < 4 or len(qw_s) < 4:
                raise RuntimeError(f"Incomplete cached K=8 traces for {cname}|{pid}: ds={len(ds_s)}, qw={len(qw_s)}")
            # Interleaved prefix [DS0, Q0, DS1, Q1] and suffix [DS2, Q2, DS3, Q3]
            pref = [ds_s[0], qw_s[0], ds_s[1], qw_s[1]]
            suf0 = [ds_s[2], qw_s[2], ds_s[3], qw_s[3]]
            sc_map_p: dict[str, float] = {}
            for side, lst in (("deepseek", ds_s), ("qwen3_8", qw_s)):
                for tr in lst:
                    si = int(tr["sample_idx"])
                    tk = str(tr.get("trace_key") or f"{side}|{pid}|{si}")
                    val = raw_sc.get(tk)
                    if val is None:
                        val = raw_sc.get(f"{side}|{pid}|{si}", 0.0)
                    sc_map_p[f"{side}|{si}"] = 0.0 if tr.get("skip_prm") or tr.get("is_length_truncated") else float(val)
            cached_prefix[(cname, pid)] = pref
            cached_suf0[(cname, pid)] = suf0
            cached_scores[(cname, pid)] = sc_map_p
        _ = smap

    return {
        "targets": targets,
        "b3_set": b3_set,
        "d3_pairs": d3_pairs,
        "probs": probs_map,
        "cached_prefix": cached_prefix,
        "cached_suf0": cached_suf0,
        "cached_scores": cached_scores,
    }


def _eval_k4_and_k8(
    pref: list[dict[str, Any]],
    pref_ws: list[float],
    suf: list[dict[str, Any]],
    suf_ws: list[float],
    *,
    tau: float = 0.6368,
) -> dict[str, Any]:
    """Evaluate fixed-prefix K=4 state and realized K=8 Full-PACT/TPCS outcome."""
    res4, _ = compute_tpcs_support(pref, pref_ws, variant="full_tpcs")
    s4 = float(res4["winner_weight_sum"]) / 5.0
    acc4 = bool(res4["majority_answer"] is not None and s4 >= tau)
    corr4 = bool(acc4 and res4["majority_correct"])

    seq8 = [*pref, *suf]
    ws8 = [*pref_ws, *suf_ws]
    res8, _ = compute_tpcs_support(seq8, ws8, variant="full_tpcs")
    s8 = float(res8["winner_weight_sum"]) / 9.0
    acc8 = bool(res8["majority_answer"] is not None and s8 >= tau)
    corr8 = bool(acc8 and res8["majority_correct"])
    raw_corr8 = bool(res8["majority_answer"] is not None and res8["majority_correct"])
    tok_suf = int(sum(int(t.get("total_tokens", 0)) for t in suf))
    return {
        "s4": round(s4, 4),
        "acc4": acc4,
        "corr4": corr4,
        "s8": round(s8, 4),
        "acc8": acc8,
        "corr8": corr8,
        "raw_corr8": raw_corr8,
        "tok_suf": tok_suf,
        "y_c100_4": 100.0 if corr4 else 0.0,
        "y_c100_8": 100.0 if corr8 else 0.0,
        "d_c100_4to8": (100.0 if corr8 else 0.0) - (100.0 if corr4 else 0.0),
    }


def analyze_b3d3_results(
    bundle: dict[str, Any],
    fresh_traces_rows: list[dict[str, Any]],
    fresh_scores_rows: list[dict[str, Any]],
    *,
    n_reps: int = 2,
    tau: float = 0.6368,
) -> dict[str, Any]:
    """Compute ANOVA within/between-problem suffix variance & B3/D3 continuation estimates."""
    sc_by_uid: dict[str, float] = {}
    for sr in fresh_scores_rows:
        uid = str(sr["trace_key"])
        sc_by_uid[uid] = 0.0 if sr.get("skipped") else _clip01(sr.get("ep1_prob", 0.0))

    tr_by_key: dict[tuple[str, str, int, str, int], dict[str, Any]] = {}
    for tr in fresh_traces_rows:
        tr_by_key[(str(tr["cohort_name"]), str(tr["problem_id"]), int(tr["rep_idx"]), str(tr["side"]), int(tr["sample_idx"]))] = tr

    targets: list[tuple[str, str]] = bundle["targets"]
    per_prob: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}

    for coh, pid in targets:
        pref = bundle["cached_prefix"][(coh, pid)]
        sc_cache = bundle["cached_scores"][(coh, pid)]
        pref_ws = [sc_cache["deepseek|0"], sc_cache["qwen3_8|0"], sc_cache["deepseek|1"], sc_cache["qwen3_8|1"]]

        suf0 = bundle["cached_suf0"][(coh, pid)]
        suf0_ws = [sc_cache["deepseek|2"], sc_cache["qwen3_8|2"], sc_cache["deepseek|3"], sc_cache["qwen3_8|3"]]
        reps_eval: dict[int, dict[str, Any]] = {0: _eval_k4_and_k8(pref, pref_ws, suf0, suf0_ws, tau=tau)}

        for r_idx in range(1, n_reps + 1):
            suf_r: list[dict[str, Any]] = []
            suf_ws_r: list[float] = []
            ok_rep = True
            for si in (2, 3):
                for side in ("deepseek", "qwen3_8"):
                    t_item = tr_by_key.get((coh, pid, r_idx, side, si))
                    if t_item is None:
                        ok_rep = False
                        break
                    uid = f"{coh}|{pid}|r{r_idx}|{side}|{si}"
                    suf_r.append(t_item)
                    suf_ws_r.append(sc_by_uid.get(uid, 0.0))
                if not ok_rep:
                    break
            if ok_rep and len(suf_r) == 4:
                reps_eval[r_idx] = _eval_k4_and_k8(pref, pref_ws, suf_r, suf_ws_r, tau=tau)
        per_prob[(coh, pid)] = reps_eval

    # 1. B3 High-disagreement fresh suffix gain evaluation
    b3_set: set[tuple[str, str]] = bundle["b3_set"]
    b3_cache_dc: list[float] = []
    b3_fresh_dc: list[float] = []
    b3_fresh_prob_means: list[float] = []
    b3_ab_to_corr = 0
    b3_ab_to_wrng = 0
    b3_fresh_n = 0
    for key in sorted(b3_set):
        rmap = per_prob[key]
        b3_cache_dc.append(float(rmap[0]["d_c100_4to8"]))
        f_dcs = [float(rmap[ri]["d_c100_4to8"]) for ri in range(1, n_reps + 1) if ri in rmap]
        if f_dcs:
            b3_fresh_prob_means.append(float(np.mean(f_dcs)))
            b3_fresh_dc.extend(f_dcs)
            for ri in range(1, n_reps + 1):
                if ri in rmap:
                    b3_fresh_n += 1
                    ev = rmap[ri]
                    if (not ev["acc4"]) and ev["corr8"]:
                        b3_ab_to_corr += 1
                    elif (not ev["acc4"]) and ev["acc8"] and (not ev["corr8"]):
                        b3_ab_to_wrng += 1

    rng = np.random.default_rng(20261212)
    b3_arr = np.asarray(b3_fresh_prob_means, dtype=np.float64)
    boot = [float(np.mean(rng.choice(b3_arr, size=len(b3_arr), replace=True))) for _ in range(2000)] if len(b3_arr) else [0.0]

    # 2. ANOVA Variance Decomposition across all problems with 3 suffix reps (0, 1, 2)
    complete_keys = [k for k in targets if all(ri in per_prob[k] for ri in range(n_reps + 1))]
    y_mat = np.asarray([[per_prob[k][ri]["y_c100_8"] / 100.0 for ri in range(n_reps + 1)] for k in complete_keys], dtype=np.float64)
    s_mat = np.asarray([[per_prob[k][ri]["s8"] for ri in range(n_reps + 1)] for k in complete_keys], dtype=np.float64)

    def _anova(mat: np.ndarray) -> dict[str, float]:
        if len(mat) < 2:
            return {"tot_var": 0.0, "within_var": 0.0, "between_var": 0.0, "within_share_pct": 0.0, "between_share_pct": 0.0}
        tot_var = float(np.var(mat, ddof=1))
        within_var = float(np.mean(np.var(mat, axis=1, ddof=1)))
        between_var = max(0.0, tot_var - within_var)
        denom = max(1e-9, within_var + between_var)
        return {
            "tot_var": round(tot_var, 5),
            "within_var": round(within_var, 5),
            "between_var": round(between_var, 5),
            "within_share_pct": round(100.0 * within_var / denom, 2),
            "between_share_pct": round(100.0 * between_var / denom, 2),
        }

    # 3. D3 Matched-Pair OOS Reproducibility (pos_pid vs neg_pid on unseen fresh reps r=1..n_reps)
    pair_rows: list[dict[str, Any]] = []
    pos_fresh_scores: list[float] = []
    neg_fresh_scores: list[float] = []
    pos_fresh_s8: list[float] = []
    neg_fresh_s8: list[float] = []
    for p in bundle["d3_pairs"]:
        c = p["cohort"]
        kp = (c, str(p["pos_pid"]))
        kn = (c, str(p["neg_pid"]))
        fp_y = [per_prob[kp][ri]["y_c100_8"] for ri in range(1, n_reps + 1) if ri in per_prob[kp]]
        fn_y = [per_prob[kn][ri]["y_c100_8"] for ri in range(1, n_reps + 1) if ri in per_prob[kn]]
        fp_s = [per_prob[kp][ri]["s8"] for ri in range(1, n_reps + 1) if ri in per_prob[kp]]
        fn_s = [per_prob[kn][ri]["s8"] for ri in range(1, n_reps + 1) if ri in per_prob[kn]]
        if fp_y and fn_y:
            mp = float(np.mean(fp_y))
            mn = float(np.mean(fn_y))
            pos_fresh_scores.append(mp)
            neg_fresh_scores.append(mn)
            pos_fresh_s8.append(float(np.mean(fp_s)))
            neg_fresh_s8.append(float(np.mean(fn_s)))
            pair_rows.append(
                {
                    "cohort": c,
                    "pos_pid": p["pos_pid"],
                    "neg_pid": p["neg_pid"],
                    "cached_diff_c100": 100.0,
                    "fresh_pos_c100": round(mp, 1),
                    "fresh_neg_c100": round(mn, 1),
                    "fresh_diff_c100": round(mp - mn, 1),
                    "fresh_diff_s8": round(float(np.mean(fp_s)) - float(np.mean(fn_s)), 4),
                }
            )

    mean_pair_diff = float(np.mean(np.asarray(pos_fresh_scores) - np.asarray(neg_fresh_scores))) if pos_fresh_scores else 0.0

    return {
        "n_unique_targets": len(targets),
        "n_complete_3rep": len(complete_keys),
        "b3_boundary_resampling": {
            "n_problems": len(b3_arr),
            "cached_rep0_mean_dc100_pp": round(float(np.mean(b3_cache_dc)), 2) if b3_cache_dc else 0.0,
            "fresh_reps_mean_dc100_pp": round(float(np.mean(b3_arr)), 2) if len(b3_arr) else 0.0,
            "fresh_reps_95ci": [round(float(np.quantile(boot, 0.025)), 2), round(float(np.quantile(boot, 0.975)), 2)],
            "fresh_abstain_to_correct_rate_pct": round(100.0 * b3_ab_to_corr / max(1, b3_fresh_n), 2),
            "fresh_abstain_to_wrong_rate_pct": round(100.0 * b3_ab_to_wrng / max(1, b3_fresh_n), 2),
        },
        "anova_variance_decomposition": {
            "binary_correct_k8": _anova(y_mat),
            "continuous_s8_shr": _anova(s_mat),
        },
        "d3_matched_pair_reproducibility": {
            "n_pairs": len(pair_rows),
            "cached_gap_c100": 100.0,
            "fresh_oos_mean_gap_c100_pp": round(mean_pair_diff, 2),
            "fresh_pos_mean_c100": round(float(np.mean(pos_fresh_scores)), 2) if pos_fresh_scores else 0.0,
            "fresh_neg_mean_c100": round(float(np.mean(neg_fresh_scores)), 2) if neg_fresh_scores else 0.0,
            "pairs": pair_rows,
        },
    }


def make_figure_b3d3(summary: dict[str, Any]) -> list[str]:
    """Generate diagnostic figure for merged B3/D3 live suffix resampling."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=220)

    # Panel 1: B3 Boundary ΔC100 (Cached vs Fresh Independent Suffixes + 95% CI)
    ax1 = axes[0]
    b3 = summary["b3_boundary_resampling"]
    lo, hi = b3["fresh_reps_95ci"]
    vals = [b3["cached_rep0_mean_dc100_pp"], b3["fresh_reps_mean_dc100_pp"]]
    ax1.bar([0, 1], vals, color=["#E69F00", "#0072B2"], width=0.5)
    ax1.errorbar([1], [vals[1]], yerr=[[vals[1] - lo], [hi - vals[1]]], fmt="none", ecolor="#000000", capsize=5, lw=1.5)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Cached Suffix (Rep 0)", "Fresh Live Suffixes\n(Rep 1 & 2, 95% CI)"])
    ax1.set_title("B3. High-Disagreement K4→K8 Gain", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean ΔC100 Gain (pp)", fontsize=9.5)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: ANOVA Variance Decomposition (Within-Problem Suffix Noise vs Latent Problem Factor)
    ax2 = axes[1]
    an_y = summary["anova_variance_decomposition"]["binary_correct_k8"]
    an_s = summary["anova_variance_decomposition"]["continuous_s8_shr"]
    x2 = np.arange(2)
    w_shares = [an_y["within_share_pct"], an_s["within_share_pct"]]
    b_shares = [an_y["between_share_pct"], an_s["between_share_pct"]]
    ax2.bar(x2, w_shares, color="#D55E00", width=0.48, label="Intrinsic Suffix Noise (Within-Prob)")
    ax2.bar(x2, b_shares, bottom=w_shares, color="#009E73", width=0.48, label="Latent Problem Signal (Between-Prob)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Binary Accepted\nCorrectness Y_K8", "Continuous Score\nS8_shr"])
    ax2.set_ylim(0, 108)
    ax2.set_title("D3. Variance Decomposition (3 Reps/Prob)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Share of Post-Prefix Variance (%)", fontsize=9.5)
    ax2.legend(fontsize=7.5, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Matched-Pair Pos vs Neg Shrinkage under Unseen Fresh Suffixes
    ax3 = axes[2]
    d3 = summary["d3_matched_pair_reproducibility"]
    ax3.bar([0, 1, 2], [100.0, d3["fresh_pos_mean_c100"], d3["fresh_neg_mean_c100"]], color=["#999999", "#0072B2", "#D55E00"], width=0.5)
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(["Cached Pair Gap\n(Selection)", "Fresh Pos Mean\n(Unseen Suffix)", "Fresh Neg Mean\n(Unseen Suffix)"])
    ax3.set_ylim(0, 110)
    ax3.set_title(f"D3. Matched-Pair OOS Gap ({d3['fresh_oos_mean_gap_c100_pp']:+.1f}pp)", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Mean K=8 C100 (%)", fontsize=9.5)
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_paths = []
    for ext in ("png", "pdf"):
        p = OUT_DIR / f"fig_b3d3_suffix_variance.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out_paths.append(str(p))
    plt.close(fig)
    return out_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-17 Merged B3 + D3 Live Suffix Resampling.")
    parser.add_argument("--prm-url", default="")
    parser.add_argument("--prm-token", default="")
    parser.add_argument("--n-reps", type=int, default=2)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_b3d3_targets_and_cache()
    targets: list[tuple[str, str]] = bundle["targets"]
    print(f"[wp17-b3d3] Targets={len(targets)} (B3={len(bundle['b3_set'])}, D3 pairs={len(bundle['d3_pairs'])}), n_reps={args.n_reps}", flush=True)

    traces_path = OUT_DIR / "suffix_traces.jsonl"
    scores_path = OUT_DIR / "suffix_scores.jsonl"
    existing_traces = load_jsonl(traces_path)
    existing_scores = load_jsonl(scores_path)

    if args.dry_run:
        print(f"[wp17-b3d3] DRY RUN OK: cached_traces={len(existing_traces)}, cached_scores={len(existing_scores)}", flush=True)
        return

    prm_url, prm_tok = resolve_prm_endpoint(args.prm_url, args.prm_token)
    prm_client = _SafeHttpPrmClient(prm_url, auth_token=prm_tok, timeout_s=90.0)
    health = prm_client.check_health()
    print(f"[wp17-b3d3] PRM Health: gpu={health.get('gpu')} total_scored={health.get('total_scored')}", flush=True)

    prov = configure_wp17_providers(timeout_s=600.0, socket_timeout_s=180.0)
    print(f"[wp17-b3d3] Providers active: {prov}", flush=True)

    clients = {
        "ds_soph": _TelemetrySSEClient(model="DeepSeek-V4.1-Flash-1017"),
        "ds_aigc": _TelemetrySSEClient(model="deepseek-v4.1-flash"),
        "qwen3_8": _TelemetrySSEClient(model="qwen3.8-flash"),
    }

    done_uids = {str(r["trace_key"]) for r in existing_traces if r.get("ok") and not r.get("is_parse_or_exec_empty")}
    # Build generation jobs
    jobs: list[tuple[str, str, int, str, int]] = []
    for coh, pid in targets:
        for rep in range(1, args.n_reps + 1):
            for si in (2, 3):
                for side in ("deepseek", "qwen3_8"):
                    uid = f"{coh}|{pid}|r{rep}|{side}|{si}"
                    if uid not in done_uids:
                        jobs.append((coh, pid, rep, side, si))

    random.Random(20261212).shuffle(jobs)
    # Interleave shuffled DeepSeek and Qwen evenly across workers
    ds_jobs = [j for j in jobs if j[3] == "deepseek"]
    qw_jobs = [j for j in jobs if j[3] == "qwen3_8"]
    interleaved: list[tuple[str, str, int, str, int]] = []
    for i in range(max(len(ds_jobs), len(qw_jobs))):
        if i < len(ds_jobs):
            interleaved.append(ds_jobs[i])
        if i < len(qw_jobs):
            interleaved.append(qw_jobs[i])
    jobs = interleaved
    print(f"[wp17-b3d3] Pending trace generation calls: {len(jobs)} (cached={len(done_uids)})", flush=True)
    trace_map: dict[str, dict[str, Any]] = {str(r["trace_key"]): r for r in existing_traces}
    io_lock = threading.Lock()

    def _run_job(idx: int, item: tuple[str, str, int, str, int]) -> dict[str, Any]:
        coh, pid, rep, side, si = item
        uid = f"{coh}|{pid}|r{rep}|{side}|{si}"
        prob = bundle["probs"][(coh, pid)]
        if side == "qwen3_8":
            cl, mname = clients["qwen3_8"], "qwen3.8-flash"
        elif idx % 10 == 0:
            cl, mname = clients["ds_aigc"], "deepseek-v4.1-flash"
        else:
            cl, mname = clients["ds_soph"], "DeepSeek-V4.1-Flash-1017"
        try:
            tr, tel = _generate_tracked_trace(prob, mname, si, cl, max_drop_retries=1)
            if (not tr.get("ok")) and side == "deepseek" and mname == "deepseek-v4.1-flash":
                tr, tel = _generate_tracked_trace(prob, "DeepSeek-V4.1-Flash-1017", si, clients["ds_soph"], max_drop_retries=1)
        except Exception as exc:  # noqa: BLE001
            if side == "deepseek" and mname == "deepseek-v4.1-flash":
                try:
                    tr, tel = _generate_tracked_trace(prob, "DeepSeek-V4.1-Flash-1017", si, clients["ds_soph"], max_drop_retries=1)
                    tr["trace_key"] = uid
                    tr["cohort_name"] = coh
                    tr["rep_idx"] = rep
                    tr["side"] = side
                    tr["telemetry"] = tel
                    return tr
                except Exception as fb_exc:  # noqa: BLE001
                    print(f"  [wp17-b3d3-FB-EXC] {uid}: {type(fb_exc).__name__}: {fb_exc}", flush=True)
            print(f"  [wp17-b3d3-EXC] {uid} ({mname}): {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            tr = {
                "trace_key": uid,
                "problem_id": pid,
                "question_group_id": prob.question_group_id,
                "source": prob.source,
                "difficulty_tag": prob.difficulty_tag,
                "split": prob.split,
                "model": mname,
                "sample_idx": si,
                "total_tokens": 0,
                "finish_reason": "worker_exception",
                "is_length_truncated": False,
                "is_parse_or_exec_empty": True,
                "extracted_answer": None,
                "correct": False,
                "response_text": "",
                "latency_s": 0.0,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            tel = {"total_attempts": 1, "failed_attempts": 1, "timeout_count": 0, "drop_retries": 0, "retry_waste_tokens": 0}
        tr["trace_key"] = uid
        tr["cohort_name"] = coh
        tr["rep_idx"] = rep
        tr["side"] = side
        tr["telemetry"] = tel
        return tr

    if jobs:
        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_job, idx, j) for idx, j in enumerate(jobs)]
            for fut in as_completed(futs):
                tr = fut.result()
                with io_lock:
                    trace_map[str(tr["trace_key"])] = tr
                    completed += 1
                    write_jsonl(traces_path, list(trace_map.values()))
                    if completed % 4 == 0 or completed == len(jobs) or completed <= 4:
                        print(
                            f"  [wp17-b3d3] Generated {completed}/{len(jobs)} "
                            f"(last={tr.get('model')}|ok={tr.get('ok')}|dt={tr.get('latency_s')}s, wall={time.perf_counter()-t0:.1f}s)",
                            flush=True,
                        )
        write_jsonl(traces_path, list(trace_map.values()))

    all_traces = list(trace_map.values())
    score_map: dict[str, dict[str, Any]] = {str(r["trace_key"]): r for r in existing_scores}
    to_score: list[dict[str, Any]] = []
    for tr in all_traces:
        uid = str(tr["trace_key"])
        is_trunc = bool(tr.get("is_length_truncated") or tr.get("finish_reason") == "length")
        norm_ans = None if is_trunc else normalize_care_answer(tr.get("extracted_answer"))
        resp_txt = str(tr.get("response_text") or "")
        should_skip = bool(is_trunc or not norm_ans or not resp_txt.strip())
        prev_sc = score_map.get(uid)
        if prev_sc is not None and (not prev_sc.get("skipped") or should_skip):
            continue
        if should_skip:
            score_map[uid] = {"trace_key": uid, "ep1_prob": 0.0, "skipped": True}
        else:
            prob = bundle["probs"][(str(tr["cohort_name"]), str(tr["problem_id"]))]
            to_score.append({"trace_key": uid, "problem": prob.problem, "response_text": resp_txt, "skip_prm": False})

    print(f"[wp17-b3d3] Scoring {len(to_score)} fresh traces on A100 PRM...", flush=True)
    for off in range(0, len(to_score), 8):
        batch = to_score[off : off + 8]
        res_list, _ = prm_client.score_items(batch)
        for sr in res_list:
            score_map[str(sr["trace_key"])] = sr
        write_jsonl(scores_path, list(score_map.values()))
    write_jsonl(scores_path, list(score_map.values()))

    summary = analyze_b3d3_results(bundle, all_traces, list(score_map.values()), n_reps=args.n_reps)
    fig_paths = make_figure_b3d3(summary)
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    summary["figure_paths"] = fig_paths
    (OUT_DIR / "b3d3_resample_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    b3r = summary["b3_boundary_resampling"]
    any_v = summary["anova_variance_decomposition"]["binary_correct_k8"]
    ans_v = summary["anova_variance_decomposition"]["continuous_s8_shr"]
    d3r = summary["d3_matched_pair_reproducibility"]
    md = [
        "# WP-17 合并 B3 + D3 在线后缀重采与方差分解报告",
        "",
        f"- **覆盖题数**：`{summary['n_unique_targets']}` 题（完整 3 次独立后缀复制 `{summary['n_complete_3rep']}` 题）· **总耗时**：`{summary['elapsed_s']}s`",
        "",
        "## 1. B3 高分歧前缀续算真增益（固定 `K=4` 前缀 + 独立在线重采 `K=4..8`）",
        "",
        f"- 原始缓存单次后缀均值：`{b3r['cached_rep0_mean_dc100_pp']:+.2f} pp`",
        f"- 独立全新后缀均值：`{b3r['fresh_reps_mean_dc100_pp']:+.2f} pp`（95% Bootstrap CI `[ {b3r['fresh_reps_95ci'][0]:+.2f}, {b3r['fresh_reps_95ci'][1]:+.2f} ]`）",
        f"- 净收益拆解：拒答转正确 `{b3r['fresh_abstain_to_correct_rate_pct']:.2f}%` vs 拒答转错误 `{b3r['fresh_abstain_to_wrong_rate_pct']:.2f}%`",
        "",
        "## 2. D3 前缀后分化方差分解（ANOVA：同题后缀内在随机性 vs 隐含题目信号）",
        "",
        "| 观测指标 | 总方差 | 题内后缀噪声方差 (占比) | 题间可复现信号方差 (占比) |",
        "| :--- | :---: | :---: | :---: |",
        f"| 二值接受正确 `Y_K8` | `{any_v['tot_var']:.4f}` | `{any_v['within_var']:.4f}` (**{any_v['within_share_pct']:.1f}%**) | `{any_v['between_var']:.4f}` (**{any_v['between_share_pct']:.1f}%**) |",
        f"| 连续收缩支持度 `S8_shr` | `{ans_v['tot_var']:.4f}` | `{ans_v['within_var']:.4f}` (**{ans_v['within_share_pct']:.1f}%**) | `{ans_v['between_var']:.4f}` (**{ans_v['between_share_pct']:.1f}%**) |",
        "",
        f"- **匹配相近前缀分化对（{d3r['n_pairs']} 对）未见后缀复现差值**：挑选时差异 `100.0pp`，在全新独立后缀中正/负组实测分别为 `{d3r['fresh_pos_mean_c100']:.1f}%` vs `{d3r['fresh_neg_mean_c100']:.1f}%`（均值差 **`{d3r['fresh_oos_mean_gap_c100_pp']:+.2f} pp`**）。",
    ]
    (OUT_DIR / "B3D3_RESAMPLE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[wp17-b3d3] COMPLETE in {summary['elapsed_s']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
