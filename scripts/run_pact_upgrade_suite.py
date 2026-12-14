"""Zero-cost PACT upgrade & reviewer-fix evaluation suite (WP-2 through WP-5).

Covers:
  - Module A (WP-2): Orthogonal truncation mechanism ablations (A0/A1/A2/A3 + Legacy CARE ref)
                     across Hard-201, frozen200, DSxGLM frozen200 (10.9% trunc), and GPQA-Diamond.
  - Module B (WP-3): 7-config verifier regime analysis (independent vs controlled-var slices)
                     and Track 1 OOF attribution of p_stat simple-set degradation (prior_adj & no_length).
  - Module C (WP-4): Matched-coverage selective risk (E-AURC, Risk@50..100%) and strict monotonic
                     post-hoc calibration (Platt & PAVA Isotonic fitted on Track 1 OOF -> frozen200).
  - Module D (WP-5): Zero-cost faithful comparisons against CISC (ACL 2025), 2/3-family LLM-as-a-Jury (2026),
                     Target-Local Verifier Choice (EMNLP 2026), Agreement Is Not Truth (EMNLP 2026),
                     and ReasonFlux-PRM (NeurIPS 2025) efficiency/cost benchmark.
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
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.motivation_v5.ms1_censored import compute_auroc
from ricl_experiment.pact import (
    STEP_FEATURE_NAMES,
    STEP_FEATURE_NAMES_NO_LENGTH,
    PactRoutingConfig,
    TriViewHybridVerifier,
    TriViewVerifierConfig,
    apply_isotonic_calibrator,
    apply_platt_calibrator,
    compute_eaurc,
    compute_ece_and_brier,
    compute_risk_at_coverage,
    compute_tie_averaged_aurc,
    compute_tpcs_support,
    ensure_canonical_answers,
    evaluate_faithful_cisc,
    evaluate_llm_jury,
    evaluate_split_conformal_risk_control,
    evaluate_target_local_verifier_choice,
    extract_step_features,
    extract_step_features_no_length,
    fit_balanced_l2_logreg,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    paired_cluster_bootstrap_selective,
    pre_canonicalize_records,
    predict_logreg,
    prior_adjust_prob,
    route_prefix_causal,
    serialize_calibrator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PORTABLE_HARD201_CACHE_DIR = REPO_ROOT / "results" / "pact_wp16" / "hard201_oof_cache"
LEGACY_GATE0A_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\gate0a_autodl")
LEGACY_STAGE2_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\stage2_prm")


def _resolve_cache_dir(env_key: str, legacy_dir: Path, required_file: str) -> Path:
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return Path(env_val)
    if (PORTABLE_HARD201_CACHE_DIR / required_file).is_file():
        return PORTABLE_HARD201_CACHE_DIR
    return legacy_dir


GATE0A_DIR = _resolve_cache_dir("PACT_GATE0A_DIR", LEGACY_GATE0A_DIR, "gate0a_meta.jsonl")
STAGE2_DIR = _resolve_cache_dir("PACT_STAGE2_DIR", LEGACY_STAGE2_DIR, "stage2b_oof5_scores.jsonl")
DS1017_DIR = Path(r"D:\project\RiCL_experiment\artifacts\care_study\pools\deepseek-v4_1-flash-1017")
PHASE0_DIR = REPO_ROOT / "results" / "wodag_v2_phase0"
TRACK2_DIR = REPO_ROOT / "results" / "wodag_v2_track2"
PHASE4_DIR = REPO_ROOT / "results" / "wodag_v2_phase4"
ALT_DIR = PHASE4_DIR / "alt_prm"
CKPT_DIR = REPO_ROOT / "results" / "wodag_v2_checkpoints"
OUT_DIR = REPO_ROOT / "results" / "pact_upgrade"

COVERAGES_FULL = (0.50, 0.70, 0.80, 0.90, 0.95, 1.00)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _group_by_cohort_pid(records: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in records:
        by_c[str(r["cohort"])][str(r["problem_id"])].append(r)
    return by_c


def _normalize_gpqa_meta(meta: list[dict[str, Any]], answer_key_path: Path) -> None:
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
            r["correct"] = letter == ref


def _build_onepass_s2b_scores(
    meta: list[dict[str, Any]],
    s2b_rows: list[dict[str, Any]],
    model_cfg: dict[str, Any],
) -> dict[str, float]:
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
    p_feat = predict_logreg(feats.matrix, mu, sd, w, b)
    return {tk: 0.5 * float(s2b_probs[tk]) + 0.5 * float(pf) for tk, pf in zip(feats.trace_keys, p_feat)}


def _apply_stage2a_model(
    meta: list[dict[str, Any]],
    s0_map: dict[str, dict[str, Any]],
    model_path: Path,
) -> dict[str, float]:
    cfg = json.loads(model_path.read_text(encoding="utf-8"))
    sub = [r for r in meta if (not r.get("skip_prm")) and (r["trace_key"] in s0_map)]
    feats = extract_step_features(sub, s0_map)
    preds = predict_logreg(
        feats.matrix,
        np.asarray(cfg["mu"], dtype=np.float64),
        np.asarray(cfg["sd"], dtype=np.float64),
        np.asarray(cfg["w"], dtype=np.float64),
        float(cfg["b"]),
    )
    return {tk: float(p) for tk, p in zip(feats.trace_keys, preds)}


def _build_wmaps(
    s0: dict[str, dict[str, Any]],
    s2a: dict[str, float],
    s2b: dict[str, float],
    onepass: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    modes = (
        ("p_zs", "zero_shot_terminal_prior"),
        ("p_stat", "trajectory_structural_calibrator"),
        ("p_adapt", "outcome_adapted_prm_head"),
        ("Dual_zs_adapt", "dual_zs_adapt"),
        ("Tri_View", "tri_view_equal"),
    )
    out = {
        name: TriViewHybridVerifier(TriViewVerifierConfig(mode=mode)).score_map(
            p_zs_scores=s0, p_stat_probs=s2a, p_adapt_probs=s2b
        )
        for name, mode in modes
    }
    if onepass is not None:
        out["OnePass_S2B_Tri"] = onepass
    return out


def _summarize_selective_draws(
    pooled_items: list[TrustworthyItem],
    pooled_k: list[int],
    n_problems: int,
    n_perms: int,
) -> dict[str, Any]:
    """Summarize mean selective-prediction metrics across permutations + pooled ECE/Brier."""
    accs: list[float] = []
    aurcs: list[float] = []
    eaurcs: list[float] = []
    aurocs: list[float] = []
    rc_lists: dict[str, list[float]] = collections.defaultdict(list)
    for d in range(n_perms):
        sl = pooled_items[d * n_problems : (d + 1) * n_problems]
        accs.append(sum(1 for x in sl if x.has_answer and x.correct) / n_problems)
        aurcs.append(compute_tie_averaged_aurc(sl))
        eaurcs.append(compute_eaurc(sl))
        au = compute_auroc([x.confidence for x in sl], [0 if (x.has_answer and x.correct) else 1 for x in sl])
        if au is not None:
            aurocs.append(float(au))
        rc = compute_risk_at_coverage(sl, coverages=COVERAGES_FULL)
        for ck, rv in rc.items():
            rc_lists[ck].append(rv)

    cal = compute_ece_and_brier(
        [float(x.confidence) if x.has_answer else 0.0 for x in pooled_items],
        [1 if (x.has_answer and x.correct) else 0 for x in pooled_items],
    )
    return {
        "n_problems": n_problems,
        "avg_k": round(float(np.mean(pooled_k)), 2),
        "avg_tok": round(float(np.mean([x.total_tokens for x in pooled_items])), 1),
        "acc": round(float(np.mean(accs)), 4),
        "aurc": round(float(np.mean(aurcs)), 5),
        "eaurc": round(float(np.mean(eaurcs)), 5),
        "auroc": round(float(np.mean(aurocs)), 4) if aurocs else None,
        "ece": cal["ece"],
        "brier": cal["brier"],
        "risk_at_coverage": {ck: round(float(np.mean(vs)), 5) for ck, vs in rc_lists.items()},
    }


def _score_fn_from_map(wmap: dict[str, float]) -> Callable[[dict[str, Any]], float]:
    return lambda t: 0.0 if t.get("skip_prm") else float(wmap.get(str(t["trace_key"]), 0.0))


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


def _run_esc_causal(seq: list[dict[str, Any]], window: int = 2) -> list[dict[str, Any]]:
    for end in range(window, len(seq) + 1, window):
        win = seq[end - window : end]
        cans = ensure_canonical_answers(win)
        valid_c = [c for t, c in zip(win, cans) if (not t.get("is_length_truncated")) and (c is not None)]
        if len(valid_c) == window and len(set(valid_c)) == 1:
            return seq[:end]
    return seq


def _run_asc_causal(seq: list[dict[str, Any]], p_stop: float = 0.90, min_k: int = 2) -> list[dict[str, Any]]:
    for end in range(min_k, len(seq) + 1):
        prefix = seq[:end]
        cans = ensure_canonical_answers(prefix)
        valid_c = [c for t, c in zip(prefix, cans) if (not t.get("is_length_truncated")) and (c is not None)]
        if not valid_c:
            continue
        counts = collections.Counter(valid_c)
        if _asc_dirichlet_pmax(tuple(sorted(counts.values(), reverse=True))) >= p_stop:
            return prefix
    return seq


def _load_all_datasets() -> dict[str, dict[str, Any]]:
    """Load all 7 evaluation configurations cleanly into memory."""
    datasets: dict[str, dict[str, Any]] = {}

    # 1. Track 1 (Hard-201 + BeyondAIME-100 + All-493)
    t1_meta = _load_jsonl(GATE0A_DIR / "gate0a_meta.jsonl")
    pre_canonicalize_records(t1_meta)
    t1_s0 = {d["trace_key"]: d for d in _load_jsonl(GATE0A_DIR / "gate0a_scores.jsonl")}
    t1_s2a_oof = {d["trace_key"]: float(d["stage2a_oof_prob"]) for d in _load_jsonl(PHASE0_DIR / "stage2a_16d_oof5_scores.jsonl")}
    t1_s2b_oof = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(STAGE2_DIR / "stage2b_oof5_scores.jsonl")}
    t1_s2a_p1 = {d["trace_key"]: float(d["stage2a_proto1_prob"]) for d in _load_jsonl(PHASE0_DIR / "stage2a_16d_protocol1_scores.jsonl")}
    t1_s2b_p1 = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(STAGE2_DIR / "stage2b_protocol1_scores.jsonl")}
    t1_by_c = _group_by_cohort_pid(t1_meta)
    h201_pids = sorted(set(t1_by_c["deepseek"]) & set(t1_by_c["qwen3_8"]))
    ba100_pids = [p for p in h201_pids if t1_by_c["deepseek"][p][0]["source"] == "beyondaime"]

    datasets["Hard-201"] = {
        "kind": "independent",
        "pids": h201_pids,
        "fam_a": t1_by_c["deepseek"],
        "fam_b": t1_by_c["qwen3_8"],
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": _build_wmaps(t1_s0, t1_s2a_oof, t1_s2b_oof),
        "meta": t1_meta,
    }
    datasets["BeyondAIME-100"] = {
        "kind": "controlled_extension",
        "pids": ba100_pids,
        "fam_a": t1_by_c["deepseek"],
        "fam_b": t1_by_c["qwen3_8"],
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": _build_wmaps(t1_s0, t1_s2a_p1, t1_s2b_p1),
    }

    # 2. Track 2 frozen200 (DS x Q38)
    f2_meta = _load_jsonl(TRACK2_DIR / "prm" / "frozen200_meta.jsonl")
    pre_canonicalize_records(f2_meta)
    f2_s0 = {d["trace_key"]: d for d in _load_jsonl(TRACK2_DIR / "prm" / "frozen200_stage0_scores.jsonl")}
    f2_s2a = {d["trace_key"]: float(d["stage2a_prob"]) for d in _load_jsonl(TRACK2_DIR / "prm" / "frozen200_stage2a_16d_scores.jsonl")}
    f2_s2b_rows = _load_jsonl(TRACK2_DIR / "prm" / "frozen200_stage2b_scores.jsonl")
    f2_s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in f2_s2b_rows}
    full_cfg = json.loads((PHASE0_DIR / "stage2a_16d_full_model.json").read_text(encoding="utf-8"))
    f2_onepass = _build_onepass_s2b_scores(f2_meta, f2_s2b_rows, full_cfg)
    f2_by_c = _group_by_cohort_pid(f2_meta)
    f2_pids = sorted(set(f2_by_c["deepseek"]) & set(f2_by_c["qwen3_8"]))

    datasets["frozen200"] = {
        "kind": "independent",
        "pids": f2_pids,
        "fam_a": f2_by_c["deepseek"],
        "fam_b": f2_by_c["qwen3_8"],
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": _build_wmaps(f2_s0, f2_s2a, f2_s2b, f2_onepass),
        "meta": f2_meta,
        "s0": f2_s0,
        "s2a": f2_s2a,
        "s2b": f2_s2b,
    }

    # 3. Phase 4 DS x GLM frozen200
    glm_meta = _load_jsonl(PHASE4_DIR / "glm_frozen200_meta.jsonl")
    ds_f2_meta = [r for r in f2_meta if r["cohort"] == "deepseek"]
    comb_glm = ds_f2_meta + glm_meta
    pre_canonicalize_records(comb_glm)
    glm_s0 = dict(f2_s0)
    glm_s0.update({d["trace_key"]: d for d in _load_jsonl(PHASE4_DIR / "glm_frozen200_stage0_scores.jsonl")})
    glm_s2b_rows = _load_jsonl(PHASE4_DIR / "glm_frozen200_stage2b_scores.jsonl")
    glm_s2b = dict(f2_s2b)
    glm_s2b.update({d["trace_key"]: float(d["ep1_prob"]) for d in glm_s2b_rows})
    glm_s2a = dict(f2_s2a)
    glm_s2a.update(_apply_stage2a_model(glm_meta, glm_s0, PHASE0_DIR / "stage2a_16d_full_model.json"))
    glm_onepass = dict(f2_onepass)
    glm_onepass.update(_build_onepass_s2b_scores(glm_meta, glm_s2b_rows, full_cfg))
    glm_by_c = _group_by_cohort_pid(comb_glm)
    glm_pids = sorted(set(glm_by_c["deepseek"]) & set(glm_by_c["glm5_3"]))

    datasets["DS_GLM_frozen200"] = {
        "kind": "controlled_extension",
        "pids": glm_pids,
        "fam_a": glm_by_c["deepseek"],
        "fam_b": glm_by_c["glm5_3"],
        "fam_a_label": "DS",
        "fam_b_label": "GLM53",
        "wmaps": _build_wmaps(glm_s0, glm_s2a, glm_s2b, glm_onepass),
        "glm_only_by_pid": glm_by_c["glm5_3"],
    }

    # 4. Phase 4 fresh2025 (anti-contamination)
    fr_meta = _load_jsonl(PHASE4_DIR / "fresh2025_meta.jsonl")
    pre_canonicalize_records(fr_meta)
    fr_s0 = {d["trace_key"]: d for d in _load_jsonl(PHASE4_DIR / "fresh2025_stage0_scores.jsonl")}
    fr_s2b_rows = _load_jsonl(PHASE4_DIR / "fresh2025_stage2b_scores.jsonl")
    fr_s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in fr_s2b_rows}
    no_a25_cfg = json.loads((PHASE0_DIR / "stage2a_16d_no_aime2025_model.json").read_text(encoding="utf-8"))
    fr_s2a = _apply_stage2a_model(fr_meta, fr_s0, PHASE0_DIR / "stage2a_16d_no_aime2025_model.json")
    fr_onepass = _build_onepass_s2b_scores(fr_meta, fr_s2b_rows, no_a25_cfg)
    fr_by_c = _group_by_cohort_pid(fr_meta)
    fr_pids = sorted(set(fr_by_c["deepseek"]) & set(fr_by_c["qwen3_8"]))

    datasets["fresh2025"] = {
        "kind": "independent",
        "pids": fr_pids,
        "fam_a": fr_by_c["deepseek"],
        "fam_b": fr_by_c["qwen3_8"],
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": _build_wmaps(fr_s0, fr_s2a, fr_s2b, fr_onepass),
    }

    # 5. Phase 4 GPQA-Diamond
    gp_meta = _load_jsonl(PHASE4_DIR / "gpqa_diamond_meta.jsonl")
    _normalize_gpqa_meta(gp_meta, PHASE4_DIR / "gpqa_diamond" / "dataset" / "answer_key.jsonl")
    pre_canonicalize_records(gp_meta)
    gp_s0 = {d["trace_key"]: d for d in _load_jsonl(PHASE4_DIR / "gpqa_diamond_stage0_scores.jsonl")}
    gp_s2b_rows = _load_jsonl(PHASE4_DIR / "gpqa_diamond_stage2b_scores.jsonl")
    gp_s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in gp_s2b_rows}
    gp_s2a = _apply_stage2a_model(gp_meta, gp_s0, PHASE0_DIR / "stage2a_16d_full_model.json")
    gp_onepass = _build_onepass_s2b_scores(gp_meta, gp_s2b_rows, full_cfg)
    gp_by_c = _group_by_cohort_pid(gp_meta)
    gp_pids = sorted(set(gp_by_c["deepseek"]) & set(gp_by_c["qwen3_8"]))

    datasets["GPQA-Diamond"] = {
        "kind": "independent",
        "pids": gp_pids,
        "fam_a": gp_by_c["deepseek"],
        "fam_b": gp_by_c["qwen3_8"],
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": _build_wmaps(gp_s0, gp_s2a, gp_s2b, gp_onepass),
    }

    # 6. Phase 4 Llama3.1-8B-PRM on frozen200
    valid_t1 = [r for r in t1_meta if not r["skip_prm"]]
    alt_s0_t1 = {d["trace_key"]: d for d in _load_jsonl(ALT_DIR / "alt_prm_track1_stage0.jsonl")}
    feats_t1 = extract_step_features(valid_t1, alt_s0_t1)
    y_t1 = np.asarray([1 if r["correct"] else 0 for r in valid_t1], dtype=np.int32)
    mu_ll, sd_ll, w_ll, b_ll = fit_balanced_l2_logreg(feats_t1.matrix, y_t1, c_reg=0.2)

    valid_f2 = [r for r in f2_meta if not r["skip_prm"]]
    alt_s0_f2 = {d["trace_key"]: d for d in _load_jsonl(ALT_DIR / "alt_prm_frozen200_stage0.jsonl")}
    alt_s2b_rows = _load_jsonl(ALT_DIR / "alt_prm_frozen200_stage2b.jsonl")
    alt_s2b_f2 = {d["trace_key"]: float(d["ep1_prob"]) for d in alt_s2b_rows}
    feats_f2 = extract_step_features(valid_f2, alt_s0_f2)
    alt_s2a_f2 = {tk: float(p) for tk, p in zip(feats_f2.trace_keys, predict_logreg(feats_f2.matrix, mu_ll, sd_ll, w_ll, b_ll))}
    ll_cfg = {"mu": mu_ll.tolist(), "sd": sd_ll.tolist(), "w": w_ll.tolist(), "b": float(b_ll)}
    alt_onepass = _build_onepass_s2b_scores(f2_meta, alt_s2b_rows, ll_cfg)

    datasets["Llama_frozen200"] = {
        "kind": "controlled_extension",
        "pids": f2_pids,
        "fam_a": f2_by_c["deepseek"],
        "fam_b": f2_by_c["qwen3_8"],
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": _build_wmaps(alt_s0_f2, alt_s2a_f2, alt_s2b_f2, alt_onepass),
    }

    return datasets


def _run_module_a_truncation_ablation(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-2: Four-way orthogonal truncation mechanism ablations + Legacy CARE reference."""
    variants = (
        ("A0_no_filter_no_penalty", "no_filter_no_penalty"),
        ("A1_filter_only_kvalid", "filter_only_kvalid"),
        ("A2_filter_unweighted_k", "filter_unweighted_k"),
        ("A3_full_tpcs", "full_tpcs"),
        ("Ref_legacy_care", "legacy_care"),
    )
    target_sets = ("Hard-201", "frozen200", "DS_GLM_frozen200", "GPQA-Diamond")
    out: dict[str, Any] = {}

    for ds_name in target_sets:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        sfn = _score_fn_from_map(ds["wmaps"]["Tri_View"])

        # Identify problems with >=1 truncated trace in the 8-trace pool
        trunc_pids = [
            p for p in pids if any(t.get("is_length_truncated") for t in (fam_a[p][:4] + fam_b[p][:4]))
        ]
        trunc_idx_set = [i for i, p in enumerate(pids) if p in set(trunc_pids)]

        pooled_items: dict[str, list[TrustworthyItem]] = {v: [] for v, _ in variants}
        pooled_k: dict[str, list[int]] = {v: [] for v, _ in variants}

        rng = random.Random(seed)
        for _ in range(n_perms):
            for pid in pids:
                a_tr = list(fam_a[pid])
                b_tr = list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                for vname, var_key in variants:
                    cfg = PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, support_variant=var_key)
                    res = route_prefix_causal(a_k4, b_k4, sfn, cfg)
                    pooled_items[vname].append(
                        TrustworthyItem(pid, res.question_group_id, vname, res.has_answer, res.correct, res.confidence, res.total_tokens)
                    )
                    pooled_k[vname].append(res.k_used)

        summary = {
            vname: _summarize_selective_draws(pooled_items[vname], pooled_k[vname], len(pids), n_perms)
            for vname, _ in variants
        }
        paired_vs_a3 = {
            f"{vname}_vs_A3_full_tpcs": paired_cluster_bootstrap_selective(
                pooled_items["A3_full_tpcs"],
                pooled_items[vname],
                n_problems=len(pids),
                n_draws=n_perms,
                coverages=(0.80, 0.90),
                n_boot=n_boot,
                seed=seed,
            )
            for vname, _ in variants
            if vname != "A3_full_tpcs"
        }

        # Truncated-problem subset diagnostics (pooled across perms for crisp subset AURC / ECE)
        trunc_subset: dict[str, Any] = {"n_trunc_problems": len(trunc_pids), "variants": {}}
        if trunc_idx_set:
            for vname, _ in variants:
                sub_its = [pooled_items[vname][d * len(pids) + idx] for d in range(n_perms) for idx in trunc_idx_set]
                sub_k = [pooled_k[vname][d * len(pids) + idx] for d in range(n_perms) for idx in trunc_idx_set]
                trunc_subset["variants"][vname] = _summarize_selective_draws(
                    sub_its, sub_k, len(trunc_idx_set), n_perms
                )

        out[ds_name] = {
            "n_problems": len(pids),
            "n_trunc_problems": len(trunc_pids),
            "summary": summary,
            "paired_vs_A3_full_tpcs": paired_vs_a3,
            "truncated_subset": trunc_subset,
        }
    return out


def _run_module_b_verifier_regime_and_attribution(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-3: 7-config regime matrix + Track 1 OOF attribution of p_stat simple-set degradation."""
    verif_order = ("p_zs", "p_stat", "p_adapt", "Dual_zs_adapt", "Tri_View", "OnePass_S2B_Tri")
    ds_order = (
        "Hard-201",
        "frozen200",
        "fresh2025",
        "GPQA-Diamond",
        "BeyondAIME-100",
        "DS_GLM_frozen200",
        "Llama_frozen200",
    )
    regime_matrix: dict[str, Any] = {}
    cfg_default = PactRoutingConfig()

    for ds_name in ds_order:
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        wmaps = ds["wmaps"]
        avail = [v for v in verif_order if v in wmaps]

        pooled_items: dict[str, list[TrustworthyItem]] = {v: [] for v in avail}
        pooled_k: dict[str, list[int]] = {v: [] for v in avail}

        rng = random.Random(seed)
        for _ in range(n_perms):
            for pid in pids:
                a_tr = list(fam_a[pid])
                b_tr = list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                for v in avail:
                    res = route_prefix_causal(a_k4, b_k4, _score_fn_from_map(wmaps[v]), cfg_default)
                    pooled_items[v].append(
                        TrustworthyItem(pid, res.question_group_id, v, res.has_answer, res.correct, res.confidence, res.total_tokens)
                    )
                    pooled_k[v].append(res.k_used)

        summary = {
            v: _summarize_selective_draws(pooled_items[v], pooled_k[v], len(pids), n_perms)
            for v in avail
        }
        paired = {
            "Tri_View_minus_p_adapt": paired_cluster_bootstrap_selective(
                pooled_items["p_adapt"],
                pooled_items["Tri_View"],
                n_problems=len(pids),
                n_draws=n_perms,
                coverages=(0.80,),
                n_boot=n_boot,
                seed=seed,
            ),
            "Dual_zs_adapt_minus_p_adapt": paired_cluster_bootstrap_selective(
                pooled_items["p_adapt"],
                pooled_items["Dual_zs_adapt"],
                n_problems=len(pids),
                n_draws=n_perms,
                coverages=(0.80,),
                n_boot=n_boot,
                seed=seed,
            ),
        }
        regime_matrix[ds_name] = {
            "kind": ds["kind"],
            "n_problems": len(pids),
            "methods": summary,
            "paired_comparisons": paired,
        }

    # Part 2: p_stat degradation attribution (Track 1 OOF fit -> Hard-201 OOF & frozen200 diagnostic)
    t1_meta = datasets["Hard-201"]["meta"]
    t1_s0 = {d["trace_key"]: d for d in _load_jsonl(GATE0A_DIR / "gate0a_scores.jsonl")}
    t1_s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(STAGE2_DIR / "stage2b_oof5_scores.jsonl")}
    folds = json.loads((STAGE2_DIR / "folds_5.json").read_text(encoding="utf-8"))

    valid_t1 = [r for r in t1_meta if not r["skip_prm"]]
    feats_16 = extract_step_features(valid_t1, t1_s0)
    feats_14 = extract_step_features_no_length(valid_t1, t1_s0)
    y_t1 = np.asarray([1 if r["correct"] else 0 for r in valid_t1], dtype=np.int32)
    fold_arr = np.asarray([folds[r["question_group_id"]] for r in valid_t1], dtype=np.int32)

    # 5-fold OOF predictions on Track 1
    oof_variants: dict[str, dict[str, float]] = {
        "p_stat_orig_16d": {},
        "p_stat_prior_adj_16d": {},
        "p_stat_no_length_14d": {},
        "p_stat_no_length_prior_adj_14d": {},
    }
    oof_arrs = {k: np.zeros(len(valid_t1), dtype=np.float64) for k in oof_variants}
    for f in range(5):
        va = fold_arr == f
        tr = ~va
        pi_tr = float(np.mean(y_t1[tr]))
        mu16, sd16, w16, b16 = fit_balanced_l2_logreg(feats_16.matrix[tr], y_t1[tr], c_reg=0.2)
        p16 = predict_logreg(feats_16.matrix[va], mu16, sd16, w16, b16)
        oof_arrs["p_stat_orig_16d"][va] = p16
        oof_arrs["p_stat_prior_adj_16d"][va] = np.asarray([prior_adjust_prob(p, pi_tr) for p in p16])

        mu14, sd14, w14, b14 = fit_balanced_l2_logreg(feats_14.matrix[tr], y_t1[tr], c_reg=0.2)
        p14 = predict_logreg(feats_14.matrix[va], mu14, sd14, w14, b14)
        oof_arrs["p_stat_no_length_14d"][va] = p14
        oof_arrs["p_stat_no_length_prior_adj_14d"][va] = np.asarray([prior_adjust_prob(p, pi_tr) for p in p14])

    for k, arr in oof_arrs.items():
        oof_variants[k] = {r["trace_key"]: float(p) for r, p in zip(valid_t1, arr)}

    # Full Track 1 models -> frozen200 diagnostic
    pi_full = float(np.mean(y_t1))
    mu16_f, sd16_f, w16_f, b16_f = fit_balanced_l2_logreg(feats_16.matrix, y_t1, c_reg=0.2)
    mu14_f, sd14_f, w14_f, b14_f = fit_balanced_l2_logreg(feats_14.matrix, y_t1, c_reg=0.2)

    f2_meta = datasets["frozen200"]["meta"]
    f2_s0 = datasets["frozen200"]["s0"]
    f2_s2b = datasets["frozen200"]["s2b"]
    valid_f2 = [r for r in f2_meta if not r["skip_prm"]]
    f2_16 = extract_step_features(valid_f2, f2_s0)
    f2_14 = extract_step_features_no_length(valid_f2, f2_s0)

    p16_f2 = predict_logreg(f2_16.matrix, mu16_f, sd16_f, w16_f, b16_f)
    p14_f2 = predict_logreg(f2_14.matrix, mu14_f, sd14_f, w14_f, b14_f)
    f2_variants = {
        "p_stat_orig_16d": {tk: float(p) for tk, p in zip(f2_16.trace_keys, p16_f2)},
        "p_stat_prior_adj_16d": {tk: prior_adjust_prob(float(p), pi_full) for tk, p in zip(f2_16.trace_keys, p16_f2)},
        "p_stat_no_length_14d": {tk: float(p) for tk, p in zip(f2_14.trace_keys, p14_f2)},
        "p_stat_no_length_prior_adj_14d": {tk: prior_adjust_prob(float(p), pi_full) for tk, p in zip(f2_14.trace_keys, p14_f2)},
    }

    # Add Tri_View_refined = 1/3*(p_zs + p_stat_no_length_prior_adj_14d + p_adapt)
    for target_dict, s0_src, s2b_src in (
        (oof_variants, t1_s0, t1_s2b),
        (f2_variants, f2_s0, f2_s2b),
    ):
        target_dict["Tri_View_refined_14d_prior"] = {
            tk: (float(s0_src[tk]["prm_last"]) + target_dict["p_stat_no_length_prior_adj_14d"][tk] + float(s2b_src[tk])) / 3.0
            for tk in target_dict["p_stat_no_length_prior_adj_14d"]
            if tk in s0_src and tk in s2b_src
        }

    # Trace-level AUROC/ECE + downstream routing for Hard-201 OOF & frozen200 Post-hoc Diagnostic
    attr_results: dict[str, Any] = {"track1_pos_rate": round(pi_full, 4), "slices": {}}
    h201_set = set(datasets["Hard-201"]["pids"])
    h201_valid = [r for r in valid_t1 if r["cohort"] in ("deepseek", "qwen3_8") and r["problem_id"] in h201_set]

    for slice_name, ds_key, vrows, vmaps_dict in (
        ("Hard-201 (Track1 5-fold OOF)", "Hard-201", h201_valid, oof_variants),
        ("frozen200 (Post-hoc Diagnostic)", "frozen200", valid_f2, f2_variants),
    ):
        ds = datasets[ds_key]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        trace_cal: dict[str, Any] = {}
        y_lbl = [1 if r["correct"] else 0 for r in vrows]
        y_err = [0 if r["correct"] else 1 for r in vrows]
        for vname, vm in vmaps_dict.items():
            ps = [float(vm[r["trace_key"]]) for r in vrows]
            cb = compute_ece_and_brier(ps, y_lbl)
            au = compute_auroc(ps, y_err)
            trace_cal[vname] = {"n": len(vrows), "auroc": round(float(au), 4) if au is not None else None, **cb}

        routing_cal: dict[str, Any] = {}
        for vname, vm in vmaps_dict.items():
            its: list[TrustworthyItem] = []
            ks: list[int] = []
            rng = random.Random(seed)
            sfn = _score_fn_from_map(vm)
            for _ in range(n_perms):
                for pid in pids:
                    a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                    rng.shuffle(a_tr)
                    rng.shuffle(b_tr)
                    res = route_prefix_causal(a_tr[:4], b_tr[:4], sfn, cfg_default)
                    its.append(TrustworthyItem(pid, res.question_group_id, vname, res.has_answer, res.correct, res.confidence, res.total_tokens))
                    ks.append(res.k_used)
            routing_cal[vname] = _summarize_selective_draws(its, ks, len(pids), n_perms)

        attr_results["slices"][slice_name] = {
            "trace_level": trace_cal,
            "routing_level": routing_cal,
        }

    return {"regime_matrix_7configs": regime_matrix, "p_stat_degradation_attribution": attr_results}


def _collect_main_baselines_and_pact(
    ds: dict[str, Any],
    *,
    n_perms: int,
    seed: int,
) -> tuple[dict[str, list[TrustworthyItem]], dict[str, list[int]]]:
    """Run standardized main baselines + PACT methods over shared n_perms."""
    pids = ds["pids"]
    fam_a, fam_b = ds["fam_a"], ds["fam_b"]
    sfn_tri = _score_fn_from_map(ds["wmaps"]["Tri_View"])
    sfn_adapt = _score_fn_from_map(ds["wmaps"]["p_adapt"])
    cfg_pact = PactRoutingConfig()

    methods = (
        "Homo_Q38_K4_SC",
        "Hetero_K8_SC",
        "Adap_Ungated_SC",
        "ESC_W2_Hetero",
        "ASC_p0.90_Hetero",
        "PACT_p_adapt_TPCS",
        "PACT_TriView_TPCS",
    )
    pooled_items: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    pooled_k: dict[str, list[int]] = {m: [] for m in methods}

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in pids:
            a_tr = list(fam_a[pid])
            b_tr = list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])

            # 1. Homo_Q38_K4_SC
            rq, cq = compute_tpcs_support(b_k4, None, variant="filter_unweighted_k")
            pooled_items["Homo_Q38_K4_SC"].append(
                TrustworthyItem(pid, gid, "Homo_Q38_K4_SC", rq["majority_answer"] is not None, bool(rq["majority_correct"]), cq, sum(int(t["total_tokens"]) for t in b_k4))
            )
            pooled_k["Homo_Q38_K4_SC"].append(4)

            # 2. Hetero_K8_SC
            h8 = a_k4 + b_k4
            rh8, ch8 = compute_tpcs_support(h8, None, variant="filter_unweighted_k")
            pooled_items["Hetero_K8_SC"].append(
                TrustworthyItem(pid, gid, "Hetero_K8_SC", rh8["majority_answer"] is not None, bool(rh8["majority_correct"]), ch8, sum(int(t["total_tokens"]) for t in h8))
            )
            pooled_k["Hetero_K8_SC"].append(8)

            # 3. Adap_Ungated_SC (2->4->8 agreement without verifier gating, unweighted TPCS)
            ru = route_prefix_causal(
                a_k4, b_k4, lambda t: 1.0, PactRoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, support_variant="filter_unweighted_k")
            )
            pooled_items["Adap_Ungated_SC"].append(
                TrustworthyItem(pid, gid, "Adap_Ungated_SC", ru.has_answer, ru.correct, ru.confidence, ru.total_tokens)
            )
            pooled_k["Adap_Ungated_SC"].append(ru.k_used)

            # 4 & 5. Interleaved causal ESC_W2 and ASC_p0.90
            interleaved = [x for pair in zip(a_k4, b_k4) for x in pair]
            for bname, seq_sel in (
                ("ESC_W2_Hetero", _run_esc_causal(interleaved, window=2)),
                ("ASC_p0.90_Hetero", _run_asc_causal(interleaved, p_stop=0.90, min_k=2)),
            ):
                rb, cb = compute_tpcs_support(seq_sel, None, variant="filter_unweighted_k")
                pooled_items[bname].append(
                    TrustworthyItem(pid, gid, bname, rb["majority_answer"] is not None, bool(rb["majority_correct"]), cb, sum(int(t["total_tokens"]) for t in seq_sel))
                )
                pooled_k[bname].append(len(seq_sel))

            # 6 & 7. PACT (p_adapt and Tri_View)
            for pname, sfn in (("PACT_p_adapt_TPCS", sfn_adapt), ("PACT_TriView_TPCS", sfn_tri)):
                rp = route_prefix_causal(a_k4, b_k4, sfn, cfg_pact)
                pooled_items[pname].append(
                    TrustworthyItem(pid, gid, pname, rp.has_answer, rp.correct, rp.confidence, rp.total_tokens)
                )
                pooled_k[pname].append(rp.k_used)

    return pooled_items, pooled_k


def _run_module_c_selective_and_posthoc_calib(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-4: Matched-coverage risk metrics + monotonic OOF post-hoc calibration (Hard-201 -> frozen200)."""
    folds = json.loads((STAGE2_DIR / "folds_5.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {"datasets": {}, "posthoc_monotonic_calibration": {}}

    pooled_by_ds: dict[str, dict[str, list[TrustworthyItem]]] = {}
    for ds_name in ("Hard-201", "frozen200"):
        ds = datasets[ds_name]
        pids = ds["pids"]
        p_items, p_k = _collect_main_baselines_and_pact(ds, n_perms=n_perms, seed=seed)
        pooled_by_ds[ds_name] = p_items

        summary = {
            m: _summarize_selective_draws(p_items[m], p_k[m], len(pids), n_perms)
            for m in p_items
        }
        paired = {
            f"PACT_TriView_vs_{ref}": paired_cluster_bootstrap_selective(
                p_items[ref],
                p_items["PACT_TriView_TPCS"],
                n_problems=len(pids),
                n_draws=n_perms,
                coverages=(0.80, 0.90),
                n_boot=n_boot,
                seed=seed,
            )
            for ref in ("Homo_Q38_K4_SC", "Hetero_K8_SC", "Adap_Ungated_SC", "ESC_W2_Hetero")
        }
        out["datasets"][ds_name] = {"summary": summary, "paired_vs_baselines": paired}

    # Monotonic Post-Hoc Calibration (Platt & Isotonic)
    h201_items_by_m = pooled_by_ds["Hard-201"]
    f200_items_by_m = pooled_by_ds["frozen200"]
    n_h201 = len(datasets["Hard-201"]["pids"])
    n_f200 = len(datasets["frozen200"]["pids"])

    for mname in ("PACT_TriView_TPCS", "PACT_p_adapt_TPCS"):
        h_items = h201_items_by_m[mname]
        f_items = f200_items_by_m[mname]

        # 5-fold grouped OOF calibration on Hard-201 (fold per question_group_id)
        h_gids = [it.question_group_id for it in h_items]
        h_fold = np.asarray([folds.get(g, 0) for g in h_gids], dtype=np.int32)
        h_scores = np.asarray([float(it.confidence) if it.has_answer else 0.0 for it in h_items], dtype=np.float64)
        h_labels = np.asarray([1 if (it.has_answer and it.correct) else 0 for it in h_items], dtype=np.int32)

        h_platt_scores = np.zeros_like(h_scores)
        h_iso_scores = np.zeros_like(h_scores)
        for f in range(5):
            va = h_fold == f
            tr = ~va
            pl_f = fit_platt_calibrator(h_scores[tr], h_labels[tr])
            is_f = fit_isotonic_calibrator(h_scores[tr], h_labels[tr])
            h_platt_scores[va] = apply_platt_calibrator(h_scores[va], pl_f)
            h_iso_scores[va] = apply_isotonic_calibrator(h_scores[va], is_f)

        # Fit on full Hard-201 (zero target leakage) -> transfer to frozen200
        platt_full = fit_platt_calibrator(h_scores, h_labels)
        iso_full = fit_isotonic_calibrator(h_scores, h_labels)
        f_scores = np.asarray([float(it.confidence) if it.has_answer else 0.0 for it in f_items], dtype=np.float64)
        f_platt_scores = apply_platt_calibrator(f_scores, platt_full)
        f_iso_scores = apply_isotonic_calibrator(f_scores, iso_full)

        def _replace_conf(its: list[TrustworthyItem], new_c: np.ndarray | list[float], tag: str) -> list[TrustworthyItem]:
            return [
                TrustworthyItem(it.problem_id, it.question_group_id, tag, it.has_answer, it.correct, float(c) if it.has_answer else 0.0, it.total_tokens)
                for it, c in zip(its, new_c)
            ]

        h_platt_its = _replace_conf(h_items, h_platt_scores, f"{mname}_Platt")
        h_iso_its = _replace_conf(h_items, h_iso_scores, f"{mname}_Isotonic")
        f_platt_its = _replace_conf(f_items, f_platt_scores, f"{mname}_Platt")
        f_iso_its = _replace_conf(f_items, f_iso_scores, f"{mname}_Isotonic")

        out["posthoc_monotonic_calibration"][mname] = {
            "fitted_on_hard201_platt": serialize_calibrator(platt_full),
            "Hard-201_OOF": {
                "raw": _summarize_selective_draws(h_items, [1] * len(h_items), n_h201, n_perms),
                "platt_oof": _summarize_selective_draws(h_platt_its, [1] * len(h_items), n_h201, n_perms),
                "isotonic_oof": _summarize_selective_draws(h_iso_its, [1] * len(h_items), n_h201, n_perms),
            },
            "frozen200_ZeroTuningTransfer": {
                "raw": _summarize_selective_draws(f_items, [1] * len(f_items), n_f200, n_perms),
                "platt_transfer": _summarize_selective_draws(f_platt_its, [1] * len(f_items), n_f200, n_perms),
                "isotonic_transfer": _summarize_selective_draws(f_iso_its, [1] * len(f_items), n_f200, n_perms),
            },
        }
    return out


def _run_module_d_related_work_comparisons(
    datasets: dict[str, dict[str, Any]],
    *,
    n_perms: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """WP-5: Zero-cost faithful baselines for 5 closely related 2025-2026 works."""
    out: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # D1. Faithful CISC (ACL 2025 Findings): DS-1017 & frozen200 (Homo + Hetero)
    # ------------------------------------------------------------------
    ds1017_cisc = {}
    if (DS1017_DIR / "cisc_conf.jsonl").exists():
        for d in _load_jsonl(DS1017_DIR / "cisc_conf.jsonl"):
            ds1017_cisc[(d["problem_id"], int(d["sample_idx"]))] = float(d["verbal_conf"]) if d.get("ok") and d.get("parsed_ok") else None

    t1_meta = datasets["Hard-201"]["meta"]
    t1_ds1017 = collections.defaultdict(list)
    for r in t1_meta:
        if r["cohort"] == "ds1017":
            t1_ds1017[r["problem_id"]].append(r)
    ds1017_pids = sorted(t1_ds1017)

    # Load Track 1 score maps for DS1017
    t1_s0 = {d["trace_key"]: d for d in _load_jsonl(GATE0A_DIR / "gate0a_scores.jsonl")}
    t1_s2a_oof = {d["trace_key"]: float(d["stage2a_oof_prob"]) for d in _load_jsonl(PHASE0_DIR / "stage2a_16d_oof5_scores.jsonl")}
    t1_s2b_oof = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(STAGE2_DIR / "stage2b_oof5_scores.jsonl")}
    t1_wmaps = _build_wmaps(t1_s0, t1_s2a_oof, t1_s2b_oof)

    ds1017_items: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
    ds1017_k: dict[str, list[int]] = collections.defaultdict(list)
    for pid in ds1017_pids:
        trs = t1_ds1017[pid]
        gid = str(trs[0]["question_group_id"])
        tok = sum(int(t["total_tokens"]) for t in trs)
        vcs = [ds1017_cisc.get((pid, int(t["sample_idx"]))) for t in trs]
        for label, nt, temp in (
            ("CISC_Faithful_Softmax_T0.1", "SOFTMAX", 0.1),
            ("CISC_Faithful_Softmax_T0.5", "SOFTMAX", 0.5),
            ("CISC_Faithful_Linear", "LINEAR", 1.0),
        ):
            cr = evaluate_faithful_cisc(trs, vcs, norm_type=nt, temp=temp)
            ds1017_items[label].append(TrustworthyItem(pid, gid, label, cr["has_answer"], cr["correct"], cr["confidence"], tok))
            ds1017_k[label].append(len(trs))
        rs, cs = compute_tpcs_support(trs, None, variant="filter_unweighted_k")
        ds1017_items["SC_TPCS_K8"].append(TrustworthyItem(pid, gid, "SC_TPCS_K8", rs["majority_answer"] is not None, bool(rs["majority_correct"]), cs, tok))
        ds1017_k["SC_TPCS_K8"].append(len(trs))
        for vn in ("p_adapt", "Tri_View"):
            ws = [0.0 if t.get("skip_prm") else float(t1_wmaps[vn].get(str(t["trace_key"]), 0.0)) for t in trs]
            rv, cv = compute_tpcs_support(trs, ws, variant="full_tpcs")
            ds1017_items[f"{vn}_TPCS_K8"].append(TrustworthyItem(pid, gid, vn, rv["majority_answer"] is not None, bool(rv["majority_correct"]), cv, tok))
            ds1017_k[f"{vn}_TPCS_K8"].append(len(trs))

    ds1017_summary = {
        m: _summarize_selective_draws(ds1017_items[m], ds1017_k[m], len(ds1017_pids), 1)
        for m in ds1017_items
    }

    # frozen200 CISC (Homo DS_K4, Homo Q38_K4, Hetero_K4, Hetero_K8)
    ds_cisc = {
        (d["problem_id"], int(d["sample_idx"])): float(d["verbal_conf"]) if d.get("ok") and d.get("parsed_ok") else None
        for d in _load_jsonl(TRACK2_DIR / "pools" / "deepseek-v4_1-flash" / "cisc_conf.jsonl")
    }
    q38_cisc = {
        (d["problem_id"], int(d["sample_idx"])): float(d["verbal_conf"]) if d.get("ok") and d.get("parsed_ok") else None
        for d in _load_jsonl(TRACK2_DIR / "pools" / "qwen3_8-flash" / "cisc_conf.jsonl")
    }
    f2 = datasets["frozen200"]
    f2_pids = f2["pids"]
    f2_a, f2_b = f2["fam_a"], f2["fam_b"]
    cisc_f2_items: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
    cisc_f2_k: dict[str, list[int]] = collections.defaultdict(list)
    sfn_tri = _score_fn_from_map(f2["wmaps"]["Tri_View"])
    sfn_adapt = _score_fn_from_map(f2["wmaps"]["p_adapt"])
    cfg_pact = PactRoutingConfig()

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in f2_pids:
            a_tr, b_tr = list(f2_a[pid]), list(f2_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])
            vc_a = [ds_cisc.get((pid, int(t["sample_idx"]))) for t in a_k4]
            vc_b = [q38_cisc.get((pid, int(t["sample_idx"]))) for t in b_k4]

            for pool_lbl, trs, vcs in (
                ("DS_K4", a_k4, vc_a),
                ("Q38_K4", b_k4, vc_b),
                ("Hetero_K4", a_k4[:2] + b_k4[:2], vc_a[:2] + vc_b[:2]),
                ("Hetero_K8", a_k4 + b_k4, vc_a + vc_b),
            ):
                for t_lbl, temp in (("T0.1", 0.1), ("T0.5", 0.5)):
                    mkey = f"CISC_Faithful_{pool_lbl}_{t_lbl}"
                    cr = evaluate_faithful_cisc(trs, vcs, norm_type="SOFTMAX", temp=temp)
                    cisc_f2_items[mkey].append(TrustworthyItem(pid, gid, mkey, cr["has_answer"], cr["correct"], cr["confidence"], cr["total_tokens"]))
                    cisc_f2_k[mkey].append(len(trs))

            for pname, sfn in (("PACT_TriView", sfn_tri), ("PACT_p_adapt", sfn_adapt)):
                rp = route_prefix_causal(a_k4, b_k4, sfn, cfg_pact)
                cisc_f2_items[pname].append(TrustworthyItem(pid, gid, pname, rp.has_answer, rp.correct, rp.confidence, rp.total_tokens))
                cisc_f2_k[pname].append(rp.k_used)

    f2_cisc_summary = {
        m: _summarize_selective_draws(cisc_f2_items[m], cisc_f2_k[m], len(f2_pids), n_perms)
        for m in cisc_f2_items
    }
    cisc_paired = {
        f"PACT_TriView_vs_{ref}": paired_cluster_bootstrap_selective(
            cisc_f2_items[ref], cisc_f2_items["PACT_TriView"], n_problems=len(f2_pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
        )
        for ref in ("CISC_Faithful_Q38_K4_T0.1", "CISC_Faithful_Hetero_K4_T0.1", "CISC_Faithful_Hetero_K8_T0.1")
    }
    out["D1_faithful_cisc"] = {
        "DS1017": ds1017_summary,
        "frozen200": f2_cisc_summary,
        "frozen200_paired_vs_PACT": cisc_paired,
    }

    # ------------------------------------------------------------------
    # D2. LLMs as a Jury (2026 Preprint): 2-family & 3-family (DS x Q38 x GLM) on frozen200
    # ------------------------------------------------------------------
    glm_by_pid = datasets["DS_GLM_frozen200"]["glm_only_by_pid"]
    jury_items: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
    jury_k: dict[str, list[int]] = collections.defaultdict(list)

    rng = random.Random(seed)
    for _ in range(n_perms):
        for pid in f2_pids:
            a_tr = list(f2_a[pid])
            b_tr = list(f2_b[pid])
            c_tr = list(glm_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            rng.shuffle(c_tr)
            a_k4, b_k4, c_k4 = a_tr[:4], b_tr[:4], c_tr[:4]
            gid = str(a_k4[0]["question_group_id"])

            jury_specs = (
                ("Jury_2Fam_DS_Q38_K4_eqFam", [a_k4[:2], b_k4[:2]], "equal_family"),
                ("Jury_2Fam_DS_Q38_K8_eqFam", [a_k4, b_k4], "equal_family"),
                ("Jury_2Fam_DS_GLM_K4_eqFam", [a_k4[:2], c_k4[:2]], "equal_family"),
                ("Jury_2Fam_DS_GLM_K8_eqFam", [a_k4, c_k4], "equal_family"),
                ("Jury_3Fam_K6_eqTrace", [a_k4[:2], b_k4[:2], c_k4[:2]], "equal_trace"),
                ("Jury_3Fam_K6_eqFam", [a_k4[:2], b_k4[:2], c_k4[:2]], "equal_family"),
                ("Jury_3Fam_K12_eqTrace", [a_k4, b_k4, c_k4], "equal_trace"),
                ("Jury_3Fam_K12_eqFam", [a_k4, b_k4, c_k4], "equal_family"),
            )
            for jname, fams, jmode in jury_specs:
                jr = evaluate_llm_jury(fams, mode=jmode)
                jury_items[jname].append(TrustworthyItem(pid, gid, jname, jr["has_answer"], jr["correct"], jr["confidence"], jr["total_tokens"]))
                jury_k[jname].append(jr["k_used"])

            # Compare with PACT on DS x Q38 and PACT on DS x GLM
            rp_dq = route_prefix_causal(a_k4, b_k4, sfn_tri, cfg_pact)
            jury_items["PACT_DS_Q38_TriView"].append(TrustworthyItem(pid, gid, "PACT_DS_Q38", rp_dq.has_answer, rp_dq.correct, rp_dq.confidence, rp_dq.total_tokens))
            jury_k["PACT_DS_Q38_TriView"].append(rp_dq.k_used)

            sfn_glm_tri = _score_fn_from_map(datasets["DS_GLM_frozen200"]["wmaps"]["Tri_View"])
            rp_dg = route_prefix_causal(a_k4, c_k4, sfn_glm_tri, cfg_pact)
            jury_items["PACT_DS_GLM_TriView"].append(TrustworthyItem(pid, gid, "PACT_DS_GLM", rp_dg.has_answer, rp_dg.correct, rp_dg.confidence, rp_dg.total_tokens))
            jury_k["PACT_DS_GLM_TriView"].append(rp_dg.k_used)

    jury_summary = {m: _summarize_selective_draws(jury_items[m], jury_k[m], len(f2_pids), n_perms) for m in jury_items}
    jury_paired = {
        f"PACT_DS_Q38_vs_{ref}": paired_cluster_bootstrap_selective(
            jury_items[ref], jury_items["PACT_DS_Q38_TriView"], n_problems=len(f2_pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
        )
        for ref in ("Jury_2Fam_DS_Q38_K8_eqFam", "Jury_3Fam_K6_eqFam", "Jury_3Fam_K12_eqFam")
    }
    jury_paired["PACT_DS_GLM_vs_Jury_2Fam_DS_GLM_K8"] = paired_cluster_bootstrap_selective(
        jury_items["Jury_2Fam_DS_GLM_K8_eqFam"], jury_items["PACT_DS_GLM_TriView"], n_problems=len(f2_pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
    )
    out["D2_llm_as_a_jury"] = {"frozen200": jury_summary, "paired_vs_PACT": jury_paired}

    # ------------------------------------------------------------------
    # D3. Target-Local Verifier Choice (EMNLP 2026 Findings)
    # ------------------------------------------------------------------
    tl_out: dict[str, Any] = {}
    for ds_name in ("Hard-201", "frozen200"):
        ds = datasets[ds_name]
        pids = ds["pids"]
        fam_a, fam_b = ds["fam_a"], ds["fam_b"]
        vmaps_all = {k: ds["wmaps"][k] for k in ("p_zs", "p_stat", "p_adapt", "Tri_View")}
        tl_items: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
        tl_k: dict[str, list[int]] = collections.defaultdict(list)
        sfn_ds_tri = _score_fn_from_map(ds["wmaps"]["Tri_View"])

        rng = random.Random(seed)
        for _ in range(n_perms):
            for pid in pids:
                a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
                rng.shuffle(a_tr)
                rng.shuffle(b_tr)
                a_k4, b_k4 = a_tr[:4], b_tr[:4]
                gid = str(a_k4[0]["question_group_id"])
                for pool_lbl, pool_trs in (("Fixed_Hetero_K4", a_k4[:2] + b_k4[:2]), ("Fixed_Hetero_K8", a_k4 + b_k4)):
                    for sel_lbl, sel_mode, fv in (
                        ("BestSingle_p_adapt", "fixed", "p_adapt"),
                        ("Tri_View", "fixed", "Tri_View"),
                        ("OraclePerProblem", "oracle_per_problem", None),
                    ):
                        mkey = f"{pool_lbl}::{sel_lbl}"
                        tr_res = evaluate_target_local_verifier_choice(pool_trs, vmaps_all, selector=sel_mode, fixed_verifier=fv)
                        tl_items[mkey].append(TrustworthyItem(pid, gid, mkey, tr_res["has_answer"], tr_res["correct"], tr_res["confidence"], tr_res["total_tokens"]))
                        tl_k[mkey].append(len(pool_trs))

                rp = route_prefix_causal(a_k4, b_k4, sfn_ds_tri, cfg_pact)
                tl_items["PACT_Joint_Route_TriView"].append(TrustworthyItem(pid, gid, "PACT", rp.has_answer, rp.correct, rp.confidence, rp.total_tokens))
                tl_k["PACT_Joint_Route_TriView"].append(rp.k_used)

        tl_summary = {m: _summarize_selective_draws(tl_items[m], tl_k[m], len(pids), n_perms) for m in tl_items}
        tl_paired = {
            f"PACT_vs_{ref}": paired_cluster_bootstrap_selective(
                tl_items[ref], tl_items["PACT_Joint_Route_TriView"], n_problems=len(pids), n_draws=n_perms, coverages=(0.80,), n_boot=n_boot, seed=seed
            )
            for ref in ("Fixed_Hetero_K4::BestSingle_p_adapt", "Fixed_Hetero_K4::OraclePerProblem", "Fixed_Hetero_K8::BestSingle_p_adapt")
        }
        tl_out[ds_name] = {"summary": tl_summary, "paired_vs_PACT": tl_paired}
    out["D3_target_local_verifier_choice"] = tl_out

    # ------------------------------------------------------------------
    # D4. Agreement Is Not Truth (EMNLP 2026): Split-Conformal Risk Control
    # ------------------------------------------------------------------
    # Protocol 1: Hard-201 (all 100 draws pooled as cal) -> frozen200 (all 100 draws)
    # Protocol 2: frozen200 group-isolated 50/50 split (no cross-question leakage)
    h201_pool, _ = _collect_main_baselines_and_pact(datasets["Hard-201"], n_perms=n_perms, seed=seed)
    f200_pool, _ = _collect_main_baselines_and_pact(datasets["frozen200"], n_perms=n_perms, seed=seed)

    rc_transfer: dict[str, Any] = {}
    for mname in ("Homo_Q38_K4_SC", "Hetero_K8_SC", "Adap_Ungated_SC", "PACT_p_adapt_TPCS", "PACT_TriView_TPCS"):
        rc_transfer[mname] = evaluate_split_conformal_risk_control(
            h201_pool[mname], f200_pool[mname], target_risks=(0.03, 0.05, 0.08, 0.10), delta=0.10, max_grid_points=50
        )

    # 50/50 group-isolated split within frozen200
    f200_split: dict[str, Any] = {}
    gids_f2 = sorted({it.question_group_id for it in f200_pool["PACT_TriView_TPCS"]})
    cal_gids = set(gids_f2[: len(gids_f2) // 2])
    for mname in ("Homo_Q38_K4_SC", "Hetero_K8_SC", "Adap_Ungated_SC", "PACT_p_adapt_TPCS", "PACT_TriView_TPCS"):
        cal_its = [it for it in f200_pool[mname] if it.question_group_id in cal_gids]
        ev_its = [it for it in f200_pool[mname] if it.question_group_id not in cal_gids]
        f200_split[mname] = evaluate_split_conformal_risk_control(
            cal_its, ev_its, target_risks=(0.01, 0.02, 0.05), delta=0.10, max_grid_points=50
        )

    out["D4_agreement_is_not_truth_risk_control"] = {
        "Hard201_to_frozen200_transfer": rc_transfer,
        "frozen200_50_50_group_split": f200_split,
    }

    # ------------------------------------------------------------------
    # D5. ReasonFlux-PRM (NeurIPS 2025) Efficiency & Cost Benchmark
    # ------------------------------------------------------------------
    ckpt_manifest = json.loads((CKPT_DIR / "CHECKPOINTS_MANIFEST.json").read_text(encoding="utf-8"))
    default_base = ckpt_manifest.get("base_model")
    f2_timing = json.loads((TRACK2_DIR / "prm" / "frozen200_gpu_timing.json").read_text(encoding="utf-8"))
    ckpt_summary: dict[str, Any] = {}
    for k, v in ckpt_manifest.get("checkpoints", ckpt_manifest).items():
        if not isinstance(v, dict):
            continue
        tm = v.get("train_timing_meta") or {}
        tp = tm.get("trainable_params")
        totp = tm.get("total_params")
        ws = tm.get("train_elapsed_s")
        ckpt_summary[k] = {
            "base_model": v.get("base_model") or tm.get("base_model") or default_base,
            "trainable_params": tp,
            "total_params": totp,
            "trainable_pct": round(100.0 * tp / totp, 4) if tp and totp else None,
            "train_wall_s": round(float(ws), 2) if ws else None,
            "train_cost_usd_est": round((float(ws) / 3600.0) * 0.35, 4) if ws else None,
        }
    out["D5_reasonflux_prm_cost_benchmark"] = {
        "checkpoints_summary": ckpt_summary,
        "frozen200_gpu_timing": f2_timing,
    }

    return out


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PACT 升级与审稿级问题清零综合评测报告",
        "",
        f"- 排列次数：`{report['n_perms']}` × 簇 Bootstrap：`{report['n_boot']}`（按 `question_group_id` 聚簇）",
        f"- 总耗时：`{report['elapsed_s']}s` · 严格零新增 API/GPU 费用 · `results/track2-frozen200/` 只读未改",
        "",
        "---",
        "",
        "## Module A (WP-2)：真·截断机制四路正交消融（移除无效 `lam` 与 `CARE` 独立主张）",
        "",
    ]
    for ds_name, d in report["module_a_truncation_ablation"].items():
        lines.extend(
            [
                f"### {ds_name} (`N={d['n_problems']}`, 含截断池题数=`{d['n_trunc_problems']}`)",
                "",
                "| 变体 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% | Risk@90% | ECE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for vname, s in d["summary"].items():
            rc = s["risk_at_coverage"]
            lines.append(
                f"| `{vname}` | {s['avg_k']:.2f} | {s['avg_tok']:,.1f} | {s['acc']:.4f} | {s['aurc']:.5f} | {s['eaurc']:.5f} | {rc['0.80']:.5f} | {rc['0.90']:.5f} | {s['ece']:.5f} |"
            )
        ts = d["truncated_subset"]
        if ts["n_trunc_problems"] > 0:
            lines.extend(["", f"- **含截断轨迹子集 (`N_trunc={ts['n_trunc_problems']}`)**：`A1 (denom=K_valid)` vs `A3 (Full TPCS, denom=K)` vs `Legacy CARE`"])
            for vn in ("A1_filter_only_kvalid", "A3_full_tpcs", "Ref_legacy_care"):
                sv = ts["variants"][vn]
                lines.append(
                    f"  - `{vn}`: Acc=`{sv['acc']:.4f}`, AURC=`{sv['aurc']:.5f}`, E-AURC=`{sv['eaurc']:.5f}`, Risk@80%=`{sv['risk_at_coverage']['0.80']:.5f}`, ECE=`{sv['ece']:.5f}`"
                )
        lines.append("")

    lines.extend(["---", "", "## Module B (WP-3)：7 组配置验证器全景适用域矩阵 & `p_stat` 退化归因", ""])
    for ds_name, d in report["module_b_verifier_regime"]["regime_matrix_7configs"].items():
        lines.extend(
            [
                f"### {ds_name} (`{d['kind']}`, `N={d['n_problems']}`)",
                "",
                "| 验证器 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for vn, s in d["methods"].items():
            lines.append(
                f"| `{vn}` | {s['avg_k']:.2f} | {s['avg_tok']:,.1f} | {s['acc']:.4f} | {s['aurc']:.5f} | {s['eaurc']:.5f} | {s['risk_at_coverage']['0.80']:.5f} |"
            )
        p_tri = d["paired_comparisons"]["Tri_View_minus_p_adapt"]
        lines.append(
            f"- `Tri_View - p_adapt`: ΔAcc=`{p_tri['acc']['diff_B_minus_A']*100:+.2f}pp` (`p={p_tri['acc']['p_value_display']}`), "
            f"ΔAURC=`{p_tri['aurc']['diff_B_minus_A']:+.5f}` (`p={p_tri['aurc']['p_value_display']}`), "
            f"ΔE-AURC=`{p_tri['eaurc']['diff_B_minus_A']:+.5f}` (`p={p_tri['eaurc']['p_value_display']}`), "
            f"ΔTok=`{p_tri['tokens']['diff_B_minus_A']:+,.1f}`"
        )
        lines.append("")

    attr = report["module_b_verifier_regime"]["p_stat_degradation_attribution"]
    lines.extend([f"### `Trajectory Structural Calibrator (p_stat)` 退化归因（Track 1 `pos_rate={attr['track1_pos_rate']}`）", ""])
    for sname, sd in attr["slices"].items():
        lines.extend(
            [
                f"#### {sname}",
                "",
                "| 变体 | Trace AUROC | Trace ECE | Trace Brier | Route Acc | Route AURC | Route E-AURC | Route Risk@80% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for vn, tc in sd["trace_level"].items():
            rc = sd["routing_level"][vn]
            lines.append(
                f"| `{vn}` | {tc['auroc']} | {tc['ece']:.5f} | {tc['brier']:.5f} | {rc['acc']:.4f} | {rc['aurc']:.5f} | {rc['eaurc']:.5f} | {rc['risk_at_coverage']['0.80']:.5f} |"
            )
        lines.append("")

    lines.extend(["---", "", "## Module C (WP-4)：等覆盖率选择性风险体系 & 单调保序后校准", ""])
    for ds_name, d in report["module_c_selective_and_calib"]["datasets"].items():
        lines.extend(
            [
                f"### {ds_name}",
                "",
                "| 方法 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@50% | Risk@80% | Risk@90% | Risk@100% | ECE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mn, s in d["summary"].items():
            rc = s["risk_at_coverage"]
            lines.append(
                f"| `{mn}` | {s['avg_k']:.2f} | {s['avg_tok']:,.1f} | {s['acc']:.4f} | {s['aurc']:.5f} | {s['eaurc']:.5f} | "
                f"{rc['0.50']:.5f} | {rc['0.80']:.5f} | {rc['0.90']:.5f} | {rc['1.00']:.5f} | {s['ece']:.5f} |"
            )
        lines.append("")

    lines.extend(["### 单调保序后校准（AURC / E-AURC / Risk@Cov 严格不变，题级 ECE 显著改善）", ""])
    for mn, cd in report["module_c_selective_and_calib"]["posthoc_monotonic_calibration"].items():
        lines.append(f"#### `{mn}` (`Platt slope={cd['fitted_on_hard201_platt']['slope']:.4f}, intercept={cd['fitted_on_hard201_platt']['intercept']:.4f}`)")
        lines.extend(["", "| 评测集 & 校准器 | AURC | E-AURC | Risk@80% | ECE | Brier |", "|---|---:|---:|---:|---:|---:|"])
        for split_lbl, split_d in (("Hard-201 OOF", cd["Hard-201_OOF"]), ("frozen200 Zero-Tuning Transfer", cd["frozen200_ZeroTuningTransfer"])):
            for cal_k, cs in split_d.items():
                lines.append(
                    f"| `{split_lbl} / {cal_k}` | {cs['aurc']:.5f} | {cs['eaurc']:.5f} | {cs['risk_at_coverage']['0.80']:.5f} | {cs['ece']:.5f} | {cs['brier']:.5f} |"
                )
        lines.append("")

    lines.extend(["---", "", "## Module D (WP-5)：五篇强相关前沿工作零成本忠实对照", ""])
    d1 = report["module_d_related_work"]["D1_faithful_cisc"]
    lines.extend(["### D1. 忠实协议 CISC (ACL 2025 Findings, `SOFTMAX(T)` 原生置信度)", "", "#### DS-1017 (`N=117, K=8`)", "| 方法 | Acc | AURC | E-AURC | Risk@80% | ECE |", "|---|---:|---:|---:|---:|---:|"])
    for mn, s in d1["DS1017"].items():
        lines.append(f"| `{mn}` | {s['acc']:.4f} | {s['aurc']:.5f} | {s['eaurc']:.5f} | {s['risk_at_coverage']['0.80']:.5f} | {s['ece']:.5f} |")
    lines.extend(["", "#### frozen200 (`N=200`, 同构 + 异构池)", "| 方法 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% | ECE |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for mn, s in d1["frozen200"].items():
        lines.append(f"| `{mn}` | {s['avg_k']:.2f} | {s['avg_tok']:,.1f} | {s['acc']:.4f} | {s['aurc']:.5f} | {s['eaurc']:.5f} | {s['risk_at_coverage']['0.80']:.5f} | {s['ece']:.5f} |")
    lines.append("")

    d2 = report["module_d_related_work"]["D2_llm_as_a_jury"]
    lines.extend(["### D2. LLMs as a Jury (2026 预印本, 2-家族 & 3-家族 `DS × Q38 × GLM`)", "", "| 方法 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% |", "|---|---:|---:|---:|---:|---:|---:|"])
    for mn, s in d2["frozen200"].items():
        lines.append(f"| `{mn}` | {s['avg_k']:.2f} | {s['avg_tok']:,.1f} | {s['acc']:.4f} | {s['aurc']:.5f} | {s['eaurc']:.5f} | {s['risk_at_coverage']['0.80']:.5f} |")
    lines.append("")

    d3 = report["module_d_related_work"]["D3_target_local_verifier_choice"]
    lines.extend(["### D3. Target-Local Verifier Choice (EMNLP 2026 Findings, 固定预算 vs 联合生成路由)", ""])
    for ds_name, dd in d3.items():
        lines.extend([f"#### {ds_name}", "| 方法 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% |", "|---|---:|---:|---:|---:|---:|---:|"])
        for mn, s in dd["summary"].items():
            lines.append(f"| `{mn}` | {s['avg_k']:.2f} | {s['avg_tok']:,.1f} | {s['acc']:.4f} | {s['aurc']:.5f} | {s['eaurc']:.5f} | {s['risk_at_coverage']['0.80']:.5f} |")
        lines.append("")

    d4 = report["module_d_related_work"]["D4_agreement_is_not_truth_risk_control"]
    lines.extend(["### D4. Agreement Is Not Truth (EMNLP 2026, Split-Conformal 有限样本风险控制)", "", "#### Hard-201 → frozen200 跨集风险阈值迁移 (`δ=0.10`)", "| 方法 | Target α | Threshold | Test Coverage | Test Risk | Controlled? |", "|---|---:|---:|---:|---:|:---:|"])
    for mn, rows in d4["Hard201_to_frozen200_transfer"].items():
        for r in rows:
            lines.append(
                f"| `{mn}` | {r['target_risk']:.2f} | {r['threshold']:.4f} | {r['test_coverage']:.4f} | {r['test_selective_risk']:.5f} | {'Yes' if r['risk_controlled'] else 'No'} |"
            )
    lines.extend(["", "#### frozen200 50/50 题组隔离 Split-Conformal (`δ=0.10`)", "| 方法 | Target α | Threshold | Test Coverage | Test Risk | Controlled? |", "|---|---:|---:|---:|---:|:---:|"])
    for mn, rows in d4["frozen200_50_50_group_split"].items():
        for r in rows:
            lines.append(
                f"| `{mn}` | {r['target_risk']:.2f} | {r['threshold']:.4f} | {r['test_coverage']:.4f} | {r['test_selective_risk']:.5f} | {'Yes' if r['risk_controlled'] else 'No'} |"
            )
    lines.append("")

    d5 = report["module_d_related_work"]["D5_reasonflux_prm_cost_benchmark"]
    lines.extend(["### D5. ReasonFlux-PRM (NeurIPS 2025) 适配成本与推理吞吐对标", "", "| Checkpoint | Base Model | Trainable % | Train Wall (s) | Est. USD |", "|---|---|---:|---:|---:|"])
    for ck, cd in d5["checkpoints_summary"].items():
        lines.append(
            f"| `{ck}` | `{cd.get('base_model')}` | {cd.get('trainable_pct')}% | {cd.get('train_wall_s')} | ${cd.get('train_cost_usd_est')} |"
        )
    lines.extend(["", f"- `frozen200_gpu_timing`: `{json.dumps(d5['frozen200_gpu_timing'], ensure_ascii=False)}`", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-cost PACT upgrade suite (WP-2..WP-5).")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = _load_all_datasets()
    print(f"[pact] loaded 7 datasets ({time.time() - t0:.1f}s)", flush=True)

    mod_a = _run_module_a_truncation_ablation(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact] Module A (WP-2 truncation ablation) done ({time.time() - t0:.1f}s)", flush=True)

    mod_b = _run_module_b_verifier_regime_and_attribution(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact] Module B (WP-3 regime + p_stat attribution) done ({time.time() - t0:.1f}s)", flush=True)

    mod_c = _run_module_c_selective_and_posthoc_calib(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact] Module C (WP-4 selective risk + post-hoc calib) done ({time.time() - t0:.1f}s)", flush=True)

    mod_d = _run_module_d_related_work_comparisons(datasets, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    print(f"[pact] Module D (WP-5 related work baselines) done ({time.time() - t0:.1f}s)", flush=True)

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "module_a_truncation_ablation": mod_a,
        "module_b_verifier_regime": mod_b,
        "module_c_selective_and_calib": mod_c,
        "module_d_related_work": mod_d,
    }
    (OUT_DIR / "pact_upgrade_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "PACT_UPGRADE_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[pact] wrote {OUT_DIR / 'PACT_UPGRADE_REPORT.md'} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
