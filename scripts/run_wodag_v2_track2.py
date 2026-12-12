"""Locked-threshold Track 2 / T9 evaluation harness for RiCL-woDAG v2.

Enforces strict read-only protection on ``results/track2-frozen200/`` and locks
all verifier and routing hyperparameters prior to blind Track 2 execution.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import math
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ricl_experiment.care_study.care_metrics import _trace_weights_for_method
from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.wodag_v2 import (
    STEP_FEATURE_NAMES,
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    check_pilot_gate,
    compute_decoupled_confidence,
    compute_tie_averaged_aurc,
    ensure_canonical_answers,
    extract_step_features,
    paired_cluster_bootstrap_delta,
    pre_canonicalize_records,
    predict_logreg,
    route_hetero_problem,
)

FROZEN_BASELINE_DIR = Path("results/track2-frozen200")
LOCKED_VERIFIER = HybridVerifierConfig(mode="tri_zero_param")
LOCKED_ROUTING = RoutingConfig(
    mode="2to4to8",
    tier1_tau=0.50,
    tier2_tau=0.50,
    tier2_min_votes=3,
    conf_rule="WinSum_over_K",
    lam=0.5,
)


def assert_safe_output_dir(out_dir: Path) -> None:
    """Refuse writes targeting the frozen Track 2 baseline directory."""
    resolved = out_dir.resolve()
    parts = [p.lower() for p in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "results" and parts[i + 1] == "track2-frozen200":
            raise PermissionError(f"Refusing to write inside frozen read-only directory: {out_dir}")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def _compute_ece_brier(probs: list[float], labels: list[int], n_bins: int = 10) -> dict[str, Any]:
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
    return {
        "n": n,
        "auroc": round(float(au), 4) if au is not None else None,
        "ece": round(ece, 5),
        "brier": round(brier, 5),
    }


def _build_onepass_s2b_scores(
    meta: list[dict[str, Any]],
    s2b_rows: list[dict[str, Any]],
    model_cfg: dict[str, Any],
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Derive 1-pass Stage2B_ep1 step-level features and combine with ep1_prob (no extra Stage0 forward)."""
    pseudo_s0: dict[str, dict[str, Any]] = {}
    s2b_probs: dict[str, float] = {}
    for d in s2b_rows:
        tk = str(d["trace_key"])
        steps = [max(1e-6, min(1.0 - 1e-6, float(x))) for x in (d.get("step_scores") or [d["ep1_prob"]])]
        s2b_probs[tk] = float(d["ep1_prob"])
        pseudo_s0[tk] = {
            "trace_key": tk,
            "prm_last": steps[-1],
            "prm_min": min(steps),
            "prm_geo": math.exp(sum(math.log(s) for s in steps) / len(steps)),
            "prm_mean": sum(steps) / len(steps),
            "prm_prod": math.exp(sum(math.log(s) for s in steps)),
            "n_steps": len(steps),
            "n_tokens": int(d.get("n_tokens", 0)),
            "step_scores": steps,
        }
    valid_meta = [r for r in meta if (not r["skip_prm"]) and (r["trace_key"] in pseudo_s0)]
    feats = extract_step_features(valid_meta, pseudo_s0)
    mu = np.asarray(model_cfg["mu"], dtype=np.float64)
    sd = np.asarray(model_cfg["sd"], dtype=np.float64)
    w = np.asarray(model_cfg["w"], dtype=np.float64)
    b = float(model_cfg["b"])
    p_2a_on_s2b = predict_logreg(feats.matrix, mu, sd, w, b)
    onepass_map: dict[str, float] = {}
    for tk, p_feat in zip(feats.trace_keys, p_2a_on_s2b):
        p_s2b = s2b_probs[tk]
        onepass_map[tk] = 0.5 * float(p_s2b) + 0.5 * float(p_feat)
    return onepass_map, pseudo_s0


def _evaluate_frozen200(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    out_dir = args.out_dir
    assert_safe_output_dir(out_dir)

    meta = _load_jsonl(args.meta)
    assert len(meta) == 1600, f"Expected 1600 frozen200 meta rows, got {len(meta)}"
    pre_canonicalize_records(meta)

    s0_rows = _load_jsonl(args.stage0)
    s2b_rows = _load_jsonl(args.stage2b)
    s0 = {d["trace_key"]: d for d in s0_rows}
    s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in s2b_rows}
    model_cfg = json.loads(args.stage2a_model.read_text(encoding="utf-8"))
    assert list(model_cfg["feature_names"]) == list(STEP_FEATURE_NAMES)
    assert model_cfg.get("apply_prior_shift") is False

    # Zero-shot Stage 2A inference using locked stage2a_16d_full_model.json
    valid_meta = [r for r in meta if not r["skip_prm"]]
    feats = extract_step_features(valid_meta, s0)
    s2a_preds = predict_logreg(
        feats.matrix,
        np.asarray(model_cfg["mu"], dtype=np.float64),
        np.asarray(model_cfg["sd"], dtype=np.float64),
        np.asarray(model_cfg["w"], dtype=np.float64),
        float(model_cfg["b"]),
    )
    s2a = {tk: float(p) for tk, p in zip(feats.trace_keys, s2a_preds)}

    s2a_out = out_dir / "prm" / "frozen200_stage2a_16d_scores.jsonl"
    with s2a_out.open("w", encoding="utf-8") as fh:
        for r in valid_meta:
            tk = r["trace_key"]
            fh.write(
                json.dumps(
                    {
                        "trace_key": tk,
                        "cohort": r["cohort"],
                        "problem_id": r["problem_id"],
                        "question_group_id": r["question_group_id"],
                        "source": r["source"],
                        "correct": bool(r["correct"]),
                        "stage2a_prob": round(s2a[tk], 6),
                    }
                )
                + "\n"
            )

    wmaps: dict[str, dict[str, float]] = {}
    for vname, mode in (
        ("Stage0_last", "stage0_last"),
        ("Stage2A_16d", "stage2a"),
        ("Stage2B_ep1", "stage2b_ep1"),
        ("Hybrid_Tri_16d", "tri_zero_param"),
    ):
        wmaps[vname] = HybridVerifier(HybridVerifierConfig(mode=mode)).score_map(
            stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b
        )
    onepass_map, _ = _build_onepass_s2b_scores(meta, s2b_rows, model_cfg)
    wmaps["OnePass_S2B_Tri"] = onepass_map

    # Trace-level calibration metrics on frozen200 valid traces
    trace_calib = {}
    labels_tr = [1 if r["correct"] else 0 for r in valid_meta]
    for v in ("Stage0_last", "Stage2A_16d", "Stage2B_ep1", "Hybrid_Tri_16d", "OnePass_S2B_Tri"):
        trace_calib[v] = _compute_ece_brier([wmaps[v][r["trace_key"]] for r in valid_meta], labels_tr)

    # Load CISC / Self-RISC / Cross-RISC baselines from pools
    ds_dir = args.pools_dir / "deepseek-v4_1-flash"
    q38_dir = args.pools_dir / "qwen3_8-flash"
    cisc_ds: dict[tuple[str, int], float | None] = {}
    cisc_q38: dict[tuple[str, int], float | None] = {}
    self_risc_ds: dict[tuple[str, str], float] = {}
    self_risc_q38: dict[tuple[str, str], float] = {}
    cross_ds_to_q38: dict[tuple[str, str], float] = {}
    cross_q38_to_ds: dict[tuple[str, str], float] = {}

    if (ds_dir / "cisc_conf.jsonl").exists():
        for d in _load_jsonl(ds_dir / "cisc_conf.jsonl"):
            cisc_ds[(d["problem_id"], int(d["sample_idx"]))] = float(d["verbal_conf"]) if d.get("ok") and d.get("parsed_ok") else None
    if (q38_dir / "cisc_conf.jsonl").exists():
        for d in _load_jsonl(q38_dir / "cisc_conf.jsonl"):
            cisc_q38[(d["problem_id"], int(d["sample_idx"]))] = float(d["verbal_conf"]) if d.get("ok") and d.get("parsed_ok") else None
    if (ds_dir / "risc_self.jsonl").exists():
        self_risc_ds = {(d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"]) for d in _load_jsonl(ds_dir / "risc_self.jsonl")}
    if (q38_dir / "risc_self.jsonl").exists():
        self_risc_q38 = {(d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"]) for d in _load_jsonl(q38_dir / "risc_self.jsonl")}
    if (ds_dir / "risc_cross_qwen3_8-flash.jsonl").exists():
        cross_ds_to_q38 = {(d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"]) for d in _load_jsonl(ds_dir / "risc_cross_qwen3_8-flash.jsonl")}
    if (q38_dir / "risc_cross_deepseek-v4_1-flash.jsonl").exists():
        cross_q38_to_ds = {(d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"]) for d in _load_jsonl(q38_dir / "risc_cross_deepseek-v4_1-flash.jsonl")}

    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)

    pids = sorted(set(by_c["deepseek"]) & set(by_c["qwen3_8"]))
    assert len(pids) == 200, f"Expected 200 paired problems, got {len(pids)}"
    source_of = {pid: by_c["deepseek"][pid][0]["source"] for pid in pids}

    # Main comparison methods on shared 100 permutations
    methods = [
        "Homo_DS_K4_SC",
        "Homo_Q38_K4_SC",
        "Hetero_K4_SC",
        "Hetero_K8_SC",
        "Adap2to4to8_Ungated_SC",
        "ESC_W2_Homo_Q38",
        "ESC_W2_Homo_DS",
        "ESC_W2_Hetero",
        "ESC_W4_Hetero",
        "ASC_p0.90_Homo_Q38",
        "ASC_p0.90_Hetero",
        "CISC_DS_K4",
        "CISC_Q38_K4",
        "SelfRISC_DS_K4",
        "SelfRISC_Q38_K4",
        "CrossRISC_DS_by_Q38_K4",
        "CrossRISC_Q38_by_DS_K4",
        "Homo_Q38_K4+Hybrid_Tri_16d",
        "Hetero_K4+Hybrid_Tri_16d",
        "Hetero_K8+Hybrid_Tri_16d",
        "RiCL_Stage0_last",
        "RiCL_Stage2A_16d",
        "RiCL_Stage2B_ep1",
        "RiCL_OnePass_S2B_Tri",
        "RiCL_woDAG_v2",
    ]
    pooled: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    draw_metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in methods}
    tier_counts = collections.Counter()

    # Load GPU timing for accurate end-to-end cost & latency accounting
    gpu_timing = json.loads(args.gpu_timing.read_text(encoding="utf-8")) if args.gpu_timing.exists() else {}
    prm_sec_mean = float(gpu_timing.get("prm_sec_per_trace_mean") or 0.40)
    s0_lat_map = {d["trace_key"]: float(d.get("latency_ms", prm_sec_mean * 1000.0)) / 1000.0 for d in s0_rows}
    s2b_lat_map = {d["trace_key"]: float(d.get("latency_ms", prm_sec_mean * 1000.0)) / 1000.0 for d in s2b_rows}

    acct_strats = ("Homo_DS_K4_SC", "Homo_Q38_K4_SC", "Hetero_K8_SC", "ESC_W2_Hetero", "ASC_p0.90_Hetero", "RiCL_OnePass_S2B_Tri", "RiCL_woDAG_v2")
    acct_acc: dict[str, dict[str, list[float]]] = {s: collections.defaultdict(list) for s in acct_strats}

    def _rec_acct(sname: str, trs: list[dict[str, Any]], api_wall_s: float, prm_passes: int) -> None:
        ds_in = ds_out = ds_reas = ds_tot = 0.0
        q_in = q_out = q_reas = q_tot = 0.0
        prm_wall = 0.0
        n_calls = 0
        for t in trs:
            if t["cohort"] == "deepseek":
                ds_in += float(t["prompt_tokens"])
                ds_out += float(t["output_tokens"])
                ds_reas += float(t["reasoning_tokens"])
                ds_tot += float(t["total_tokens"])
            else:
                q_in += float(t["prompt_tokens"])
                q_out += float(t["output_tokens"])
                q_reas += float(t["reasoning_tokens"])
                q_tot += float(t["total_tokens"])
            if prm_passes > 0 and not t.get("skip_prm"):
                n_calls += prm_passes
                tk = str(t["trace_key"])
                prm_wall += s0_lat_map.get(tk, prm_sec_mean) if prm_passes >= 2 else 0.0
                prm_wall += s2b_lat_map.get(tk, prm_sec_mean)
        st = acct_acc[sname]
        st["ds_in"].append(ds_in)
        st["ds_out"].append(ds_out)
        st["ds_reas"].append(ds_reas)
        st["ds_tot"].append(ds_tot)
        st["q_in"].append(q_in)
        st["q_out"].append(q_out)
        st["q_reas"].append(q_reas)
        st["q_tot"].append(q_tot)
        st["prm_calls"].append(float(n_calls))
        st["prm_wall_s"].append(prm_wall)
        st["api_wall_s"].append(api_wall_s)
        st["e2e_wall_s"].append(api_wall_s + prm_wall)

    rng = random.Random(args.seed)
    cfg_ungated = RoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, conf_rule="CARE", lam=0.5)

    for _ in range(args.n_perms):
        per_draw: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
        per_k: dict[str, list[int]] = {m: [] for m in methods}
        for pid in pids:
            a_tr = list(by_c["deepseek"][pid])
            b_tr = list(by_c["qwen3_8"][pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            a_k2, b_k2 = a_k4[:2], b_k4[:2]
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
            gid = str(a_k4[0]["question_group_id"])

            def _push(mname: str, trs: list[dict[str, Any]], has_ans: bool, corr: bool, conf: float, k_used: int, tok: int | None = None) -> None:
                ttok = sum(int(t["total_tokens"]) for t in trs) if tok is None else tok
                it = TrustworthyItem(pid, gid, mname, has_ans, corr, conf, ttok)
                per_draw[mname].append(it)
                pooled[mname].append(it)
                per_k[mname].append(k_used)

            # Fixed SC
            for mname, trs in (
                ("Homo_DS_K4_SC", a_k4),
                ("Homo_Q38_K4_SC", b_k4),
                ("Hetero_K4_SC", a_k2 + b_k2),
                ("Hetero_K8_SC", a_k4 + b_k4),
            ):
                r_sc, c_sc = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
                _push(mname, trs, r_sc["majority_answer"] is not None, bool(r_sc["majority_correct"]), c_sc, len(trs))
            _rec_acct("Homo_DS_K4_SC", a_k4, max(float(t["latency_s"]) for t in a_k4), 0)
            _rec_acct("Homo_Q38_K4_SC", b_k4, max(float(t["latency_s"]) for t in b_k4), 0)
            _rec_acct("Hetero_K8_SC", a_k4 + b_k4, max(float(t["latency_s"]) for t in a_k4 + b_k4), 0)

            ung = route_hetero_problem(a_k4, b_k4, lambda t: 1.0 if not t.get("skip_prm") else 0.0, cfg_ungated)
            _push("Adap2to4to8_Ungated_SC", [], ung.has_answer, ung.correct, ung.confidence, ung.k_used, ung.total_tokens)

            # ESC / ASC baselines
            for mname, seq, algo, param in (
                ("ESC_W2_Homo_Q38", b_k4, "esc", 2),
                ("ESC_W2_Homo_DS", a_k4, "esc", 2),
                ("ESC_W2_Hetero", interleaved, "esc", 2),
                ("ESC_W4_Hetero", interleaved, "esc", 4),
                ("ASC_p0.90_Homo_Q38", b_k4, "asc", 0.90),
                ("ASC_p0.90_Hetero", interleaved, "asc", 0.90),
            ):
                pref, k_u = _run_esc_causal(seq, int(param)) if algo == "esc" else _run_asc_causal(seq, float(param))
                rp, cp = compute_decoupled_confidence(pref, [1.0] * len(pref), rule="CARE", lam=0.5)
                _push(mname, pref, rp["majority_answer"] is not None, bool(rp["majority_correct"]), cp, k_u)
                if mname == "ESC_W2_Hetero":
                    wall = sum(max(float(t["latency_s"]) for t in pref[i : i + 2]) for i in range(0, k_u, 2))
                    _rec_acct("ESC_W2_Hetero", pref, wall, 0)
                elif mname == "ASC_p0.90_Hetero":
                    wall = max(float(t["latency_s"]) for t in pref[:2]) + sum(float(t["latency_s"]) for t in pref[2:])
                    _rec_acct("ASC_p0.90_Hetero", pref, wall, 0)

            # CISC / Self-RISC / Cross-RISC baselines
            for mname, trs, method_lbl, c_map, r_map in (
                ("CISC_DS_K4", a_k4, "CISC", cisc_ds, None),
                ("CISC_Q38_K4", b_k4, "CISC", cisc_q38, None),
                ("SelfRISC_DS_K4", a_k4, "Self-RISC", None, self_risc_ds),
                ("SelfRISC_Q38_K4", b_k4, "Self-RISC", None, self_risc_q38),
                ("CrossRISC_DS_by_Q38_K4", a_k4, "Cross-RISC", None, cross_ds_to_q38),
                ("CrossRISC_Q38_by_DS_K4", b_k4, "Cross-RISC", None, cross_q38_to_ds),
            ):
                ws = _trace_weights_for_method(trs, method=method_lbl, cisc_map=c_map, risc_map=r_map)
                rr, cr = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
                _push(mname, trs, rr["majority_answer"] is not None, bool(rr["majority_correct"]), cr, len(trs))

            # Hybrid_Tri_16d on fixed pools + component ablations on 2->4->8
            tri_wm = wmaps["Hybrid_Tri_16d"]
            tri_sfn = lambda t: 0.0 if t.get("skip_prm") else float(tri_wm.get(str(t["trace_key"]), 0.0))
            for mname, trs in (
                ("Homo_Q38_K4+Hybrid_Tri_16d", b_k4),
                ("Hetero_K4+Hybrid_Tri_16d", a_k2 + b_k2),
                ("Hetero_K8+Hybrid_Tri_16d", a_k4 + b_k4),
            ):
                rh, ch = compute_decoupled_confidence(trs, [tri_sfn(t) for t in trs], rule="WinSum_over_K", lam=0.5)
                _push(mname, trs, rh["majority_answer"] is not None, bool(rh["majority_correct"]), ch, len(trs))

            for mname, vkey in (
                ("RiCL_Stage0_last", "Stage0_last"),
                ("RiCL_Stage2A_16d", "Stage2A_16d"),
                ("RiCL_Stage2B_ep1", "Stage2B_ep1"),
                ("RiCL_OnePass_S2B_Tri", "OnePass_S2B_Tri"),
                ("RiCL_woDAG_v2", "Hybrid_Tri_16d"),
            ):
                wm = wmaps[vkey]
                sfn = lambda t, _wm=wm: 0.0 if t.get("skip_prm") else float(_wm.get(str(t["trace_key"]), 0.0))
                vr = route_hetero_problem(a_k4, b_k4, sfn, LOCKED_ROUTING)
                _push(mname, [], vr.has_answer, vr.correct, vr.confidence, vr.k_used, vr.total_tokens)
                if mname == "RiCL_woDAG_v2":
                    tier_counts[f"Tier_{vr.exit_tier}"] += 1
                if mname in ("RiCL_OnePass_S2B_Tri", "RiCL_woDAG_v2"):
                    used = [a_k4[0], b_k4[0]] if vr.exit_tier == 1 else (a_k4[:2] + b_k4[:2] if vr.exit_tier == 2 else a_k4 + b_k4)
                    if vr.exit_tier == 1:
                        wall = max(float(a_k4[0]["latency_s"]), float(b_k4[0]["latency_s"]))
                    elif vr.exit_tier == 2:
                        wall = max(float(a_k4[0]["latency_s"]), float(b_k4[0]["latency_s"])) + max(float(a_k4[1]["latency_s"]), float(b_k4[1]["latency_s"]))
                    else:
                        wall = (
                            max(float(a_k4[0]["latency_s"]), float(b_k4[0]["latency_s"]))
                            + max(float(a_k4[1]["latency_s"]), float(b_k4[1]["latency_s"]))
                            + max(float(t["latency_s"]) for t in (a_k4[2], a_k4[3], b_k4[2], b_k4[3]))
                        )
                    _rec_acct(mname, used, wall, 1 if mname == "RiCL_OnePass_S2B_Tri" else 2)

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

    comparisons = {}
    for ref in (
        "Homo_DS_K4_SC",
        "Homo_Q38_K4_SC",
        "Hetero_K4_SC",
        "Hetero_K8_SC",
        "Adap2to4to8_Ungated_SC",
        "ESC_W2_Homo_Q38",
        "ESC_W2_Hetero",
        "ESC_W4_Hetero",
        "ASC_p0.90_Homo_Q38",
        "ASC_p0.90_Hetero",
        "CISC_Q38_K4",
        "SelfRISC_Q38_K4",
        "CrossRISC_Q38_by_DS_K4",
        "Homo_Q38_K4+Hybrid_Tri_16d",
        "Hetero_K4+Hybrid_Tri_16d",
        "Hetero_K8+Hybrid_Tri_16d",
        "RiCL_Stage0_last",
        "RiCL_Stage2A_16d",
        "RiCL_Stage2B_ep1",
        "RiCL_OnePass_S2B_Tri",
    ):
        comparisons[f"vs_{ref}"] = paired_cluster_bootstrap_delta(
            pooled[ref], pooled["RiCL_woDAG_v2"], n_problems=len(pids), n_draws=args.n_perms, n_boot=args.n_boot, seed=args.seed
        )

    gate_check = check_pilot_gate(
        {
            "methods": {
                "Homo_Q38_K4_SC": summary["Homo_Q38_K4_SC"],
                "Hetero_SC_K8": summary["Hetero_K8_SC"],
                "RiCL_woDAG_v2": summary["RiCL_woDAG_v2"],
            },
            "comparisons": comparisons,
        },
        strong_homo_key="Homo_Q38_K4_SC",
    )

    # Source-level breakdown (math500, olympiadbench, omni_math)
    by_source: dict[str, Any] = {}
    for src in ("math500", "olympiadbench", "omni_math"):
        src_idx = [i for i, p in enumerate(pids) if source_of[p] == src]
        src_m = {}
        for mname in ("Homo_DS_K4_SC", "Homo_Q38_K4_SC", "Hetero_K8_SC", "ESC_W2_Hetero", "ASC_p0.90_Hetero", "RiCL_Stage2B_ep1", "RiCL_woDAG_v2"):
            s_items = [pooled[mname][d * len(pids) + i] for d in range(args.n_perms) for i in src_idx]
            s_aurcs = [
                compute_tie_averaged_aurc([pooled[mname][d * len(pids) + i] for i in src_idx])
                for d in range(args.n_perms)
            ]
            src_m[mname] = {
                "n_problems": len(src_idx),
                "acc": round(sum(1 for x in s_items if x.has_answer and x.correct) / len(s_items), 4),
                "aurc": round(float(np.mean(s_aurcs)), 5),
                "avg_tok": round(sum(x.total_tokens for x in s_items) / len(s_items), 1),
            }
        # Paired bootstrap vs Homo_Q38_K4_SC on this source
        src_ref_its = [pooled["Homo_Q38_K4_SC"][d * len(pids) + i] for d in range(args.n_perms) for i in src_idx]
        src_v2_its = [pooled["RiCL_woDAG_v2"][d * len(pids) + i] for d in range(args.n_perms) for i in src_idx]
        src_m["vs_Homo_Q38_K4_SC"] = paired_cluster_bootstrap_delta(
            src_ref_its, src_v2_its, n_problems=len(src_idx), n_draws=args.n_perms, n_boot=args.n_boot, seed=args.seed
        )
        by_source[src] = src_m

    # API + GPU Asymmetric USD Pareto accounting
    ds_in_tok = 0.28 / 1e6
    ds_out_tok = 0.42 / 1e6
    gpu_usd_hr = 0.35
    cost_accounting = {}
    for sname in acct_strats:
        st = acct_acc[sname]
        ds_in = float(np.mean(st["ds_in"]))
        ds_out = float(np.mean(st["ds_out"]))
        ds_tot = float(np.mean(st["ds_tot"]))
        q_in = float(np.mean(st["q_in"]))
        q_out = float(np.mean(st["q_out"]))
        q_tot = float(np.mean(st["q_tot"]))
        prm_w = float(np.mean(st["prm_wall_s"]))
        prm_usd = (prm_w / 3600.0) * gpu_usd_hr
        ds_usd = ds_in * ds_in_tok + ds_out * ds_out_tok
        usd_ratios = {f"ratio_{r:.2f}": round(ds_usd + r * (q_in * ds_in_tok + q_out * ds_out_tok) + prm_usd, 6) for r in (0.50, 1.00, 2.00)}
        e2e = np.asarray(st["e2e_wall_s"], dtype=np.float64)
        cost_accounting[sname] = {
            "ds_tokens": round(ds_tot, 1),
            "q38_tokens": round(q_tot, 1),
            "combined_tokens": round(ds_tot + q_tot, 1),
            "prm_calls": round(float(np.mean(st["prm_calls"])), 2),
            "prm_wall_s": round(prm_w, 3),
            "prm_gpu_usd": round(prm_usd, 6),
            "total_usd_by_q38_to_ds_ratio": usd_ratios,
            "e2e_p50_s": round(float(np.percentile(e2e, 50)), 2),
            "e2e_p95_s": round(float(np.percentile(e2e, 95)), 2),
        }

    pass8 = sum(1 for pid in pids if any(t["correct"] for t in by_c["deepseek"][pid] + by_c["qwen3_8"][pid])) / len(pids)
    tot_tc = sum(tier_counts.values())
    tier_dist = {k: round(v / max(1, tot_tc), 4) for k, v in sorted(tier_counts.items())}

    report = {
        "locked_verifier": LOCKED_VERIFIER.__dict__,
        "locked_routing": LOCKED_ROUTING.__dict__,
        "n_problems": len(pids),
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "pass_at_8_oracle": round(pass8, 4),
        "tier_distribution": tier_dist,
        "trace_calibration": trace_calib,
        "methods": summary,
        "paired_bootstrap_vs_v2": comparisons,
        "frozen200_gate_check": gate_check,
        "by_source": by_source,
        "cost_and_latency_accounting": cost_accounting,
        "gpu_timing": gpu_timing,
        "elapsed_s": round(time.time() - t0, 2),
    }

    json_p = out_dir / "track2_frozen200_report.json"
    md_p = out_dir / "TRACK2_FROZEN200_REPORT.md"
    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render Markdown summary
    v2 = summary["RiCL_woDAG_v2"]
    q38_ref = summary["Homo_Q38_K4_SC"]
    k8_ref = summary["Hetero_K8_SC"]
    lines = [
        "# RiCL-woDAG v2 Track 2 / T9 `frozen200` 锁定冻结盲测报告（#57）",
        "",
        f"- 盲测规模：`N={len(pids)}`（`50 MATH-500 + 50 OlympiadBench + 100 Omni-MATH`），与训练集零题组重叠；`100` 排列 × `2000` QuestionGroup 簇 Bootstrap",
        "- 锁定配置：`Hybrid_Tri_16d`（等权 `1/3 Stage0_last + 1/3 Stage2A_16d + 1/3 Stage2B_ep1`，无 prior shift） + `2→4→8 (τ₁=0.50, τ₂=0.50, min_votes=3, WinSum_over_K, λ=0.5)`",
        f"- 门禁判定：`passed={gate_check['passed']}` | `tier1 / tier2 / tier3`: `{tier_dist}` | Oracle Pass@8: `{pass8:.4f}`",
        "",
        "## 1. 主表对照",
        "",
        "| 方法 | Avg K | Avg Tokens | Acc | AURC | AUROC | v2 − Method ΔAcc (p) | v2 − Method ΔAURC (p) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    lines.append(f"| **`RiCL_woDAG_v2` (锁定)** | **{v2['avg_k']:.2f}** | **{v2['avg_tok']:,.1f}** | **{v2['acc']:.4f}** | **{v2['aurc']:.5f}** | **{v2['auroc']:.4f}** | — | — |")
    for m in methods[:-1]:
        d = summary[m]
        ck = f"vs_{m}"
        if ck in comparisons:
            pb = comparisons[ck]
            dacc = f"{pb['acc']['diff_B_minus_A']*100:+.2f}pp (`{pb['acc']['p_value_display']}`)"
            daurc = f"{pb['aurc']['diff_B_minus_A']:+.5f} (`{pb['aurc']['p_value_display']}`)"
        else:
            dacc, daurc = f"{(v2['acc']-d['acc'])*100:+.2f}pp", f"{(v2['aurc']-d['aurc']):+.5f}"
        lines.append(f"| `{m}` | {d['avg_k']:.2f} | {d['avg_tok']:,.1f} | {d['acc']:.4f} | {d['aurc']:.5f} | {d['auroc']} | {dacc} | {daurc} |")

    lines.extend(["", "## 2. 分基准子源拆解", "", "| 子源 (N) | Homo Q38 K=4 Acc / Tok | Hetero K=8 SC Acc / Tok | RiCL_woDAG_v2 Acc / Tok | ΔAcc vs Q38 (p) | Token 省 vs Q38 |", "|---|---|---|---|---|---|"])
    for src in ("math500", "olympiadbench", "omni_math"):
        bs = by_source[src]
        pb = bs["vs_Homo_Q38_K4_SC"]["acc"]
        tok_sav = (bs["RiCL_woDAG_v2"]["avg_tok"] - bs["Homo_Q38_K4_SC"]["avg_tok"]) / bs["Homo_Q38_K4_SC"]["avg_tok"] * 100.0
        lines.append(
            f"| `{src}` ({bs['RiCL_woDAG_v2']['n_problems']}) | {bs['Homo_Q38_K4_SC']['acc']:.4f} / {bs['Homo_Q38_K4_SC']['avg_tok']:,.0f} | "
            f"{bs['Hetero_K8_SC']['acc']:.4f} / {bs['Hetero_K8_SC']['avg_tok']:,.0f} | "
            f"**{bs['RiCL_woDAG_v2']['acc']:.4f} / {bs['RiCL_woDAG_v2']['avg_tok']:,.0f}** | "
            f"{pb['diff_B_minus_A']*100:+.2f}pp (`{pb['p_value_display']}`) | {tok_sav:+.1f}% |"
        )

    lines.extend(["", "## 3. 实测 API + GPU 非对称成本与延迟", "", "| 策略 | 总 Tokens (DS / Q38) | 总 USD (Q/DS=0.5x / 1.0x / 2.0x) | PRM GPU 秒 / USD | 端到端 P50 / P95 延迟 |", "|---|---|---|---|---|"])
    for sname in acct_strats:
        ca = cost_accounting[sname]
        u = ca["total_usd_by_q38_to_ds_ratio"]
        lines.append(
            f"| `{sname}` | {ca['combined_tokens']:,.0f} ({ca['ds_tokens']:,.0f} / {ca['q38_tokens']:,.0f}) | "
            f"\\${u['ratio_0.50']:.5f} / \\${u['ratio_1.00']:.5f} / \\${u['ratio_2.00']:.5f} | "
            f"{ca['prm_wall_s']:.2f}s / \\${ca['prm_gpu_usd']:.5f} | {ca['e2e_p50_s']:.1f}s / {ca['e2e_p95_s']:.1f}s |"
        )
    lines.append("")
    md_p.write_text("\n".join(lines), encoding="utf-8")
    print(f"[track2] wrote {json_p} and {md_p} in {report['elapsed_s']}s", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 / T9 locked harness for RiCL-woDAG v2.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/wodag_v2_track2"), help="Non-frozen output directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate locked config and read-only guard without running inference")
    parser.add_argument("--run-blind", action="store_true", help="Execute locked Track 2 / T9 blind evaluation on frozen200 scores")
    parser.add_argument("--meta", type=Path, default=Path("results/wodag_v2_track2/prm/frozen200_meta.jsonl"))
    parser.add_argument("--stage0", type=Path, default=Path("results/wodag_v2_track2/prm/frozen200_stage0_scores.jsonl"))
    parser.add_argument("--stage2b", type=Path, default=Path("results/wodag_v2_track2/prm/frozen200_stage2b_scores.jsonl"))
    parser.add_argument("--gpu-timing", type=Path, default=Path("results/wodag_v2_track2/prm/frozen200_gpu_timing.json"))
    parser.add_argument("--stage2a-model", type=Path, default=Path("results/wodag_v2_phase0/stage2a_16d_full_model.json"))
    parser.add_argument("--pools-dir", type=Path, default=Path("results/wodag_v2_track2/pools"))
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_safe_output_dir(args.out_dir)
    payload = {
        "dry_run": bool(args.dry_run),
        "frozen_dir_protected": str(FROZEN_BASELINE_DIR),
        "locked_verifier": LOCKED_VERIFIER.__dict__,
        "locked_routing": LOCKED_ROUTING.__dict__,
        "out_dir": str(args.out_dir),
    }
    if args.dry_run:
        print("DRY_RUN_OK", json.dumps(payload))
        return

    if args.run_blind:
        _evaluate_frozen200(args)
        return

    raise NotImplementedError(
        "Pass --dry-run to validate configuration or --run-blind to run locked Track 2 / T9 evaluation."
    )


if __name__ == "__main__":
    main()
