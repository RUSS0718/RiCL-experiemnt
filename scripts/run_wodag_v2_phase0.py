"""Phase 0 (#62): Zero-API-cost leakage removal audit, metric unification, and decisive offline evaluation."""

from __future__ import annotations

import collections
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from ricl_experiment.care_study.care_metrics import _trace_weights_for_method
from ricl_experiment.evaluation.trustworthy import TrustworthyItem, compute_risk_coverage_curve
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
    fit_balanced_l2_logreg,
    paired_cluster_bootstrap_delta,
    predict_logreg,
    regime_of,
    route_hetero_problem,
)

GATE0A_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\gate0a_autodl")
STAGE2_DIR = Path(r"C:\Users\CQX\.gemini\antigravity\brain\4e03578d-f0c5-421b-8ad8-ef7aaa95a2bf\scratch\stage2_prm")
DS1017_DIR = Path(r"D:\project\RiCL_experiment\artifacts\care_study\pools\deepseek-v4_1-flash-1017")
FROZEN200_PROBLEMS = Path(r"D:\project\RiCL-woDAG-v2\results\track2-frozen200\dataset\problems.jsonl")
OUT_DIR = Path(r"D:\project\RiCL-woDAG-v2\results\wodag_v2_phase0")

VERIFIER_ORDER = (
    "Stage0_last",
    "Stage2A_16d",
    "Stage2B_ep1",
    "Dual_2A16_2Bep1",
    "Hybrid_Tri_16d",
    "Stage2B_ep2",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_stage2a_16d(
    meta: list[dict[str, Any]],
    s0: dict[str, dict[str, Any]],
    folds: dict[str, int],
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Refit leak-free 16D Stage 2A logistic regression (Protocol 1 + 5-fold OOF + full/no-aime2025 models)."""
    valid_meta = [r for r in meta if not r["skip_prm"]]
    feats = extract_step_features(valid_meta, s0)
    assert feats.matrix.shape[1] == 16
    assert feats.trace_keys == [r["trace_key"] for r in valid_meta]

    X = feats.matrix
    y = np.asarray([1 if r["correct"] else 0 for r in valid_meta], dtype=np.int32)
    gids = [r["question_group_id"] for r in valid_meta]
    fold_arr = np.asarray([folds[g] for g in gids], dtype=np.int32)
    src_arr = np.asarray([r["source"] for r in valid_meta])

    # Protocol 2: 5-fold grouped OOF
    oof_probs = np.zeros(len(valid_meta), dtype=np.float64)
    oof_rows: list[dict[str, Any]] = []
    for f in range(5):
        va_m = fold_arr == f
        tr_m = ~va_m
        assert len({g for g, m in zip(gids, tr_m) if m} & {g for g, m in zip(gids, va_m) if m}) == 0
        mu, sd, w, b = fit_balanced_l2_logreg(X[tr_m], y[tr_m], c_reg=0.2)
        oof_probs[va_m] = predict_logreg(X[va_m], mu, sd, w, b)

    for r, p in zip(valid_meta, oof_probs):
        oof_rows.append(
            {
                "trace_key": r["trace_key"],
                "cohort": r["cohort"],
                "problem_id": r["problem_id"],
                "question_group_id": r["question_group_id"],
                "source": r["source"],
                "fold": int(folds[r["question_group_id"]]),
                "correct": bool(r["correct"]),
                "stage2a_oof_prob": round(float(p), 6),
            }
        )
    _write_jsonl(OUT_DIR / "stage2a_16d_oof5_scores.jsonl", oof_rows)

    # Protocol 1: train != beyondaime, blind test == beyondaime
    tr1 = src_arr != "beyondaime"
    te1 = src_arr == "beyondaime"
    assert len({g for g, m in zip(gids, tr1) if m} & {g for g, m in zip(gids, te1) if m}) == 0
    mu1, sd1, w1, b1 = fit_balanced_l2_logreg(X[tr1], y[tr1], c_reg=0.2)
    p1_raw = predict_logreg(X[te1], mu1, sd1, w1, b1)
    p1_rows: list[dict[str, Any]] = []
    p1_map: dict[str, float] = {}
    for r, p in zip((row for row, m in zip(valid_meta, te1) if m), p1_raw):
        tk = r["trace_key"]
        p1_map[tk] = float(p)
        p1_rows.append(
            {
                "trace_key": tk,
                "cohort": r["cohort"],
                "problem_id": r["problem_id"],
                "question_group_id": r["question_group_id"],
                "source": r["source"],
                "correct": bool(r["correct"]),
                "stage2a_proto1_prob": round(float(p), 6),
            }
        )
    _write_jsonl(OUT_DIR / "stage2a_16d_protocol1_scores.jsonl", p1_rows)

    # Full-pool & anti-contamination (no aime_2025) inference models for Phase 1 / Phase 4
    def _save_model(mask: np.ndarray, fname: str) -> dict[str, Any]:
        mu_f, sd_f, w_f, b_f = fit_balanced_l2_logreg(X[mask], y[mask], c_reg=0.2)
        payload = {
            "feature_names": list(STEP_FEATURE_NAMES),
            "c_reg": 0.2,
            "n_train": int(np.sum(mask)),
            "apply_prior_shift": False,
            "mu": mu_f.tolist(),
            "sd": sd_f.tolist(),
            "w": w_f.tolist(),
            "b": float(b_f),
        }
        (OUT_DIR / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    full_model = _save_model(np.ones(len(valid_meta), dtype=bool), "stage2a_16d_full_model.json")
    no_a25_model = _save_model(src_arr != "aime_2025", "stage2a_16d_no_aime2025_model.json")

    oof_map = {r["trace_key"]: float(p) for r, p in zip(valid_meta, oof_probs)}
    return oof_map, p1_map, {"full_n": full_model["n_train"], "no_aime2025_n": no_a25_model["n_train"]}


def _summarize_items(items: list[TrustworthyItem]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n": 0}
    rc = compute_risk_coverage_curve(items, coverage_grid=(0.80,))
    acc = sum(1 for x in items if x.has_answer and x.correct) / n
    aurc = compute_tie_averaged_aurc(items)
    au = compute_auroc([x.confidence for x in items], [0 if (x.has_answer and x.correct) else 1 for x in items])
    r80 = rc["grid"].get("0.80", {}).get("selective_risk")
    return {
        "n": n,
        "acc": round(acc, 4),
        "aurc": round(aurc, 5),
        "risk80": round(float(r80), 5) if r80 is not None else None,
        "auroc": round(float(au), 4) if au is not None else None,
    }


def _eval_single_family_slice(
    meta: list[dict[str, Any]],
    wmaps: dict[str, dict[str, float]],
    cohorts: tuple[str, ...],
    filter_fn: Any,
    conf_rule: str = "WinSum_over_K",
) -> dict[str, Any]:
    by_cp: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta:
        if r["cohort"] in cohorts and filter_fn(r):
            by_cp[(r["cohort"], r["problem_id"])].append(r)

    items_by_m: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
    for k in sorted(by_cp):
        trs = by_cp[k]
        cohort, pid = k
        gid = str(trs[0]["question_group_id"])
        tok = sum(int(t["total_tokens"]) for t in trs)
        r0, c0 = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
        items_by_m["Maj@K_CARE"].append(
            TrustworthyItem(f"{cohort}:{pid}", gid, "Maj@K_CARE", r0["majority_answer"] is not None, bool(r0["majority_correct"]), c0, tok)
        )
        for mname, wm in wmaps.items():
            ws = [float(wm[t["trace_key"]]) if (not t["skip_prm"] and t["trace_key"] in wm) else 0.0 for t in trs]
            res, conf = compute_decoupled_confidence(trs, ws, rule=conf_rule, lam=0.5)
            items_by_m[mname].append(
                TrustworthyItem(f"{cohort}:{pid}", gid, mname, res["majority_answer"] is not None, bool(res["majority_correct"]), conf, tok)
            )
    return {"n_problems": len(by_cp), "methods": {m: _summarize_items(its) for m, its in items_by_m.items()}}


def _eval_ds1017(
    meta: list[dict[str, Any]],
    wmaps: dict[str, dict[str, float]],
    conf_rule: str = "WinSum_over_K",
) -> dict[str, Any]:
    by_p: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta:
        if r["cohort"] == "ds1017":
            by_p[r["problem_id"]].append(r)

    cisc_map: dict[tuple[str, int], float | None] = {}
    self_risc: dict[tuple[str, str], float] = {}
    cross_risc: dict[tuple[str, str], float] = {}
    if (DS1017_DIR / "cisc_conf.jsonl").exists():
        for d in _load_jsonl(DS1017_DIR / "cisc_conf.jsonl"):
            cisc_map[(d["problem_id"], int(d["sample_idx"]))] = float(d["verbal_conf"]) if d.get("ok") and d.get("parsed_ok") else None
    if (DS1017_DIR / "risc_self.jsonl").exists():
        self_risc = {(d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"]) for d in _load_jsonl(DS1017_DIR / "risc_self.jsonl")}
    if (DS1017_DIR / "risc_cross_glm-5_3-flash.jsonl").exists():
        cross_risc = {
            (d["problem_id"], str(d["canonical_answer"])): float(d["p_yes"])
            for d in _load_jsonl(DS1017_DIR / "risc_cross_glm-5_3-flash.jsonl")
        }

    items_by_m: dict[str, list[TrustworthyItem]] = collections.defaultdict(list)
    for pid in sorted(by_p):
        trs = by_p[pid]
        gid = str(trs[0]["question_group_id"])
        tok = sum(int(t["total_tokens"]) for t in trs)

        # SC
        res_sc, conf_sc = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
        items_by_m["SC_CARE"].append(
            TrustworthyItem(pid, gid, "SC_CARE", res_sc["majority_answer"] is not None, bool(res_sc["majority_correct"]), conf_sc, tok)
        )
        if cisc_map:
            ws = _trace_weights_for_method(trs, method="CISC", cisc_map=cisc_map)
            res_c, conf_c = compute_decoupled_confidence(trs, ws, rule=conf_rule, lam=0.5)
            items_by_m["CISC"].append(TrustworthyItem(pid, gid, "CISC", res_c["majority_answer"] is not None, bool(res_c["majority_correct"]), conf_c, tok))
        if self_risc:
            ws = _trace_weights_for_method(trs, method="Self-RISC", risc_map=self_risc)
            res_sr, conf_sr = compute_decoupled_confidence(trs, ws, rule=conf_rule, lam=0.5)
            items_by_m["Self_RISC"].append(
                TrustworthyItem(pid, gid, "Self_RISC", res_sr["majority_answer"] is not None, bool(res_sr["majority_correct"]), conf_sr, tok)
            )
        if cross_risc:
            ws = _trace_weights_for_method(trs, method="Cross-RISC", risc_map=cross_risc)
            res_cr, conf_cr = compute_decoupled_confidence(trs, ws, rule=conf_rule, lam=0.5)
            items_by_m["Cross_RISC_GLM"].append(
                TrustworthyItem(pid, gid, "Cross_RISC_GLM", res_cr["majority_answer"] is not None, bool(res_cr["majority_correct"]), conf_cr, tok)
            )
        for wname, wm in wmaps.items():
            ws = [float(wm[t["trace_key"]]) if (not t["skip_prm"] and t["trace_key"] in wm) else 0.0 for t in trs]
            res, conf = compute_decoupled_confidence(trs, ws, rule=conf_rule, lam=0.5)
            items_by_m[wname].append(
                TrustworthyItem(pid, gid, wname, res["majority_answer"] is not None, bool(res["majority_correct"]), conf, tok)
            )
    return {"n_problems": len(by_p), "methods": {m: _summarize_items(its) for m, its in items_by_m.items()}}


def _eval_trace_and_cwcr(
    meta: list[dict[str, Any]],
    wmaps: dict[str, dict[str, float]],
    *,
    cohorts: tuple[str, ...],
    filter_fn: Any,
) -> dict[str, Any]:
    valid_traces = [r for r in meta if (not r["skip_prm"]) and r["cohort"] in cohorts and filter_fn(r)]
    errs_tr = [0 if r["correct"] else 1 for r in valid_traces]

    by_cp: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta:
        if r["cohort"] in cohorts and filter_fn(r):
            by_cp[(r["cohort"], r["problem_id"])].append(r)

    clean_problems: list[tuple[bool, list[dict[str, Any]]]] = []
    for k in sorted(by_cp):
        trs = by_cp[k]
        if len(trs) == 4:
            # Build local canonical answers to classify clean regime without lookahead
            cans = ensure_canonical_answers(trs)
            non_null = [c for c in cans if c is not None]
            if len(non_null) == 4 and len(set(non_null)) == 1 and all(not t.get("is_length_truncated") for t in trs):
                clean_problems.append((bool(trs[0]["correct"]), trs))

    clean_errs = [0 if ok else 1 for ok, _ in clean_problems]
    out: dict[str, Any] = {
        "n_valid_traces": len(valid_traces),
        "n_clean_k4": len(clean_problems),
        "n_clean_wrong": sum(clean_errs),
        "trace_auroc": {},
        "cw_cr_auroc": {},
    }
    for mname, wm in wmaps.items():
        tr_scores = [float(wm[r["trace_key"]]) for r in valid_traces]
        out["trace_auroc"][mname] = round(float(compute_auroc(tr_scores, errs_tr) or 0.0), 4)
        cw_scores = [
            float(np.mean([float(wm[t["trace_key"]]) for t in trs if not t["skip_prm"]]))
            for _, trs in clean_problems
        ]
        out["cw_cr_auroc"][mname] = round(float(compute_auroc(cw_scores, clean_errs) or 0.0), 4)
    return out


def _run_decisive_hetero_suite(
    name: str,
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    *,
    fam_a_label: str,
    fam_b_label: str,
    wmaps: dict[str, dict[str, float]],
    n_perms: int = 100,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 10 ablation families across all verifiers on identical shared permutations."""
    verifiers = [v for v in VERIFIER_ORDER if v in wmaps]
    methods: list[str] = [
        f"Homo_{fam_a_label}_K4_SC",
        f"Homo_{fam_b_label}_K4_SC",
        "Hetero_K4_SC",
        "Hetero_K8_SC",
        "Adap2to4to8_Ungated_SC",
    ]
    for v in verifiers:
        methods.extend(
            [
                f"Homo_{fam_a_label}_K4+{v}",
                f"Homo_{fam_b_label}_K4+{v}",
                f"Hetero_K4+{v}",
                f"Hetero_K8+{v}",
                f"Adap2to4to8_Ungated+{v}",
                f"RiCL_woDAG_v2+{v}",
            ]
        )

    pooled: dict[str, list[TrustworthyItem]] = {m: [] for m in methods}
    draw_metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in methods}
    ungated_t1_stats = {"exits": 0, "wrong_exits": 0, "total": 0}
    gated_t1_stats: dict[str, dict[str, int]] = {v: {"exits": 0, "wrong_exits": 0, "t2_exits": 0, "t3_exits": 0, "total": 0} for v in verifiers}

    pass8 = sum(1 for pid in pids if any(t["correct"] for t in fam_a_by_pid[pid] + fam_b_by_pid[pid])) / len(pids)
    rng = random.Random(seed)
    cfg_gated = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)
    cfg_ungated_sc = RoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, conf_rule="CARE", lam=0.5)
    cfg_ungated_w = RoutingConfig(mode="2to4to8", tier1_tau=0.0, tier2_tau=0.0, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)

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
            gid = str(a_k4[0]["question_group_id"])

            # Uniform SC baselines (fixed K=4/4/8)
            for mname, trs in (
                (f"Homo_{fam_a_label}_K4_SC", a_k4),
                (f"Homo_{fam_b_label}_K4_SC", b_k4),
                ("Hetero_K4_SC", a_k2 + b_k2),
                ("Hetero_K8_SC", a_k4 + b_k4),
            ):
                res, conf = compute_decoupled_confidence(trs, [1.0] * len(trs), rule="CARE", lam=0.5)
                tok = sum(int(t["total_tokens"]) for t in trs)
                it = TrustworthyItem(pid, gid, mname, res["majority_answer"] is not None, bool(res["majority_correct"]), conf, tok)
                per_draw[mname].append(it)
                pooled[mname].append(it)
                per_k[mname].append(len(trs))

            # Ungated SC adaptive routing (pure agreement, tau=0)
            ung_sc = route_hetero_problem(a_k4, b_k4, lambda t: 1.0 if not t.get("skip_prm") else 0.0, cfg_ungated_sc)
            ungated_t1_stats["total"] += 1
            if ung_sc.exit_tier == 1:
                ungated_t1_stats["exits"] += 1
                if not ung_sc.correct:
                    ungated_t1_stats["wrong_exits"] += 1
            it_usc = TrustworthyItem(pid, gid, "Adap2to4to8_Ungated_SC", ung_sc.has_answer, ung_sc.correct, ung_sc.confidence, ung_sc.total_tokens)
            per_draw["Adap2to4to8_Ungated_SC"].append(it_usc)
            pooled["Adap2to4to8_Ungated_SC"].append(it_usc)
            per_k["Adap2to4to8_Ungated_SC"].append(ung_sc.k_used)

            # Per-verifier conditions
            for v in verifiers:
                wm = wmaps[v]

                def sfn(t: dict[str, Any], _wm: dict[str, float] = wm) -> float:
                    return 0.0 if t.get("skip_prm") else float(_wm.get(str(t["trace_key"]), 0.0))

                for mname, trs in (
                    (f"Homo_{fam_a_label}_K4+{v}", a_k4),
                    (f"Homo_{fam_b_label}_K4+{v}", b_k4),
                    (f"Hetero_K4+{v}", a_k2 + b_k2),
                    (f"Hetero_K8+{v}", a_k4 + b_k4),
                ):
                    ws = [sfn(t) for t in trs]
                    res, conf = compute_decoupled_confidence(trs, ws, rule="WinSum_over_K", lam=0.5)
                    tok = sum(int(t["total_tokens"]) for t in trs)
                    it = TrustworthyItem(pid, gid, mname, res["majority_answer"] is not None, bool(res["majority_correct"]), conf, tok)
                    per_draw[mname].append(it)
                    pooled[mname].append(it)
                    per_k[mname].append(len(trs))

                ung_w = route_hetero_problem(a_k4, b_k4, sfn, cfg_ungated_w)
                it_uw = TrustworthyItem(pid, gid, f"Adap2to4to8_Ungated+{v}", ung_w.has_answer, ung_w.correct, ung_w.confidence, ung_w.total_tokens)
                per_draw[f"Adap2to4to8_Ungated+{v}"].append(it_uw)
                pooled[f"Adap2to4to8_Ungated+{v}"].append(it_uw)
                per_k[f"Adap2to4to8_Ungated+{v}"].append(ung_w.k_used)

                v2 = route_hetero_problem(a_k4, b_k4, sfn, cfg_gated)
                gated_t1_stats[v]["total"] += 1
                if v2.exit_tier == 1:
                    gated_t1_stats[v]["exits"] += 1
                    if not v2.correct:
                        gated_t1_stats[v]["wrong_exits"] += 1
                elif v2.exit_tier == 2:
                    gated_t1_stats[v]["t2_exits"] += 1
                else:
                    gated_t1_stats[v]["t3_exits"] += 1
                it_v2 = TrustworthyItem(pid, gid, f"RiCL_woDAG_v2+{v}", v2.has_answer, v2.correct, v2.confidence, v2.total_tokens)
                per_draw[f"RiCL_woDAG_v2+{v}"].append(it_v2)
                pooled[f"RiCL_woDAG_v2+{v}"].append(it_v2)
                per_k[f"RiCL_woDAG_v2+{v}"].append(v2.k_used)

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

    # Key paired comparisons for Stage2B_ep1 and Hybrid_Tri_16d + Stage2B_ep1 vs Hybrid_Tri_16d
    paired: dict[str, Any] = {}
    for focus_v in ("Hybrid_Tri_16d", "Stage2B_ep1"):
        if focus_v not in wmaps:
            continue
        tgt = f"RiCL_woDAG_v2+{focus_v}"
        refs = [
            f"Homo_{fam_a_label}_K4_SC",
            f"Homo_{fam_b_label}_K4_SC",
            f"Homo_{fam_a_label}_K4+{focus_v}",
            f"Homo_{fam_b_label}_K4+{focus_v}",
            "Hetero_K4_SC",
            f"Hetero_K4+{focus_v}",
            "Hetero_K8_SC",
            f"Hetero_K8+{focus_v}",
            "Adap2to4to8_Ungated_SC",
            f"Adap2to4to8_Ungated+{focus_v}",
        ]
        paired[tgt] = {
            f"vs_{ref}": paired_cluster_bootstrap_delta(
                pooled[ref],
                pooled[tgt],
                n_problems=len(pids),
                n_draws=n_perms,
                n_boot=n_boot,
                seed=seed,
            )
            for ref in refs
        }

    if "Hybrid_Tri_16d" in wmaps and "Stage2B_ep1" in wmaps:
        paired["Stage2B_ep1_vs_Hybrid_Tri_16d"] = paired_cluster_bootstrap_delta(
            pooled["RiCL_woDAG_v2+Hybrid_Tri_16d"],
            pooled["RiCL_woDAG_v2+Stage2B_ep1"],
            n_problems=len(pids),
            n_draws=n_perms,
            n_boot=n_boot,
            seed=seed,
        )

    # Tier-1 double-wrong resonance diagnostics
    tot_u = max(1, ungated_t1_stats["total"])
    routing_diag = {
        "ungated_tier1_exit_rate": round(ungated_t1_stats["exits"] / tot_u, 4),
        "ungated_tier1_double_wrong_rate_of_exits": round(ungated_t1_stats["wrong_exits"] / max(1, ungated_t1_stats["exits"]), 4),
        "ungated_tier1_double_wrong_rate_overall": round(ungated_t1_stats["wrong_exits"] / tot_u, 4),
        "gated": {
            v: {
                "tier1_exit_rate": round(st["exits"] / max(1, st["total"]), 4),
                "tier2_exit_rate": round(st["t2_exits"] / max(1, st["total"]), 4),
                "tier3_exit_rate": round(st["t3_exits"] / max(1, st["total"]), 4),
                "tier1_double_wrong_rate_of_exits": round(st["wrong_exits"] / max(1, st["exits"]), 4),
                "tier1_double_wrong_rate_overall": round(st["wrong_exits"] / max(1, st["total"]), 4),
            }
            for v, st in gated_t1_stats.items()
        },
    }

    # Pilot gate compatibility check if this is Hard-201
    pilot_gates = {}
    if fam_b_label == "Q38" and name == "Hard201":
        for v in verifiers:
            rep_v = {
                "methods": {
                    "Homo_Q38_K4_SC": summary["Homo_Q38_K4_SC"],
                    "Hetero_SC_K8": summary["Hetero_K8_SC"],
                    "RiCL_woDAG_v2": summary[f"RiCL_woDAG_v2+{v}"],
                },
                "comparisons": {
                    "vs_Homo_Q38_K4_SC": (
                        paired[f"RiCL_woDAG_v2+{v}"]["vs_Homo_Q38_K4_SC"]
                        if f"RiCL_woDAG_v2+{v}" in paired
                        else paired_cluster_bootstrap_delta(
                            pooled["Homo_Q38_K4_SC"],
                            pooled[f"RiCL_woDAG_v2+{v}"],
                            n_problems=len(pids),
                            n_draws=n_perms,
                            n_boot=n_boot,
                            seed=seed,
                        )
                    )
                },
            }
            pilot_gates[v] = check_pilot_gate(rep_v, strong_homo_key="Homo_Q38_K4_SC")

    return {
        "dataset": name,
        "n_problems": len(pids),
        "pass_at_8_oracle": round(pass8, 4),
        "methods": summary,
        "paired_bootstrap_B_minus_A": paired,
        "routing_diagnostics": routing_diag,
        "pilot_gates": pilot_gates,
        "_pooled_items": pooled,
    }


def _eval_confidence_ablation(
    pids: list[str],
    fam_a_by_pid: dict[str, list[dict[str, Any]]],
    fam_b_by_pid: dict[str, list[dict[str, Any]]],
    wm: dict[str, float],
    *,
    n_perms: int = 100,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fix trajectory selection and answer choice; swap only confidence rule (CARE / CARE_x_WinMeanP / WinSum_over_K)."""
    rules = ("CARE", "CARE_x_WinMeanP", "WinSum_over_K")
    pooled: dict[str, list[TrustworthyItem]] = {r: [] for r in rules}
    draw_metrics: dict[str, dict[str, list[float]]] = {r: collections.defaultdict(list) for r in rules}
    rng = random.Random(seed)
    base_cfg = RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5)

    def sfn(t: dict[str, Any]) -> float:
        return 0.0 if t.get("skip_prm") else float(wm.get(str(t["trace_key"]), 0.0))

    for _ in range(n_perms):
        per_draw: dict[str, list[TrustworthyItem]] = {r: [] for r in rules}
        for pid in pids:
            a_tr = list(fam_a_by_pid[pid])
            b_tr = list(fam_b_by_pid[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            a_k4, b_k4 = a_tr[:4], b_tr[:4]
            gid = str(a_k4[0]["question_group_id"])

            # Route once with WinSum_over_K to lock selected_traces (routing decisions do not depend on conf_rule)
            v2_ref = route_hetero_problem(a_k4, b_k4, sfn, base_cfg)
            for rule in rules:
                v2_r = route_hetero_problem(
                    a_k4,
                    b_k4,
                    sfn,
                    RoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule=rule, lam=0.5),
                )
                assert v2_r.selected_answer == v2_ref.selected_answer and v2_r.correct == v2_ref.correct
                it = TrustworthyItem(pid, gid, rule, v2_r.has_answer, v2_r.correct, v2_r.confidence, v2_r.total_tokens)
                per_draw[rule].append(it)
                pooled[rule].append(it)

        for rule in rules:
            its = per_draw[rule]
            rc = compute_risk_coverage_curve(its, coverage_grid=(0.80,))
            draw_metrics[rule]["acc"].append(sum(1 for x in its if x.has_answer and x.correct) / len(its))
            draw_metrics[rule]["aurc"].append(compute_tie_averaged_aurc(its))
            au = compute_auroc([x.confidence for x in its], [0 if (x.has_answer and x.correct) else 1 for x in its])
            if au is not None:
                draw_metrics[rule]["auroc"].append(float(au))
            r80 = rc["grid"].get("0.80", {}).get("selective_risk")
            if r80 is not None:
                draw_metrics[rule]["risk80"].append(float(r80))

    summary = {
        r: {
            "acc": round(float(np.mean(draw_metrics[r]["acc"])), 4),
            "aurc": round(float(np.mean(draw_metrics[r]["aurc"])), 5),
            "risk80": round(float(np.mean(draw_metrics[r]["risk80"])), 5) if draw_metrics[r]["risk80"] else None,
            "auroc": round(float(np.mean(draw_metrics[r]["auroc"])), 4) if draw_metrics[r]["auroc"] else None,
        }
        for r in rules
    }
    comp = {
        "WinSum_over_K_vs_CARE": paired_cluster_bootstrap_delta(
            pooled["CARE"], pooled["WinSum_over_K"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
        "CARE_x_WinMeanP_vs_CARE": paired_cluster_bootstrap_delta(
            pooled["CARE"], pooled["CARE_x_WinMeanP"], n_problems=len(pids), n_draws=n_perms, n_boot=n_boot, seed=seed
        ),
    }
    return {"methods": summary, "comparisons": comp}


def _compute_subset_overlap_matrix(meta: list[dict[str, Any]]) -> dict[str, Any]:
    by_c: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c[r["cohort"]][r["problem_id"]].append(r)

    def _gids_from_cp(pairs: list[tuple[str, str]]) -> set[str]:
        return {str(by_c[c][p][0]["question_group_id"]) for c, p in pairs}

    subsets: dict[str, dict[str, Any]] = {}
    k4_pairs = [(c, p) for c in ("deepseek", "qwen3_8", "glm5_3") for p in sorted(by_c[c])]
    unseen_pairs = [(c, p) for c, p in k4_pairs if not by_c[c][p][0]["in_dev52"]]
    dev52_pairs = [(c, p) for c, p in k4_pairs if by_c[c][p][0]["in_dev52"]]
    hard201_pids = sorted(set(by_c["deepseek"]) & set(by_c["qwen3_8"]))
    beyond100_pids = [p for p in hard201_pids if by_c["deepseek"][p][0]["source"] == "beyondaime"]
    ds1017_pids = sorted(by_c["ds1017"])
    ds_glm_pids = sorted(set(by_c["ds1017"]) & set(by_c["glm5_3"]))

    raw_defs = {
        "all493_k4": k4_pairs,
        "unseen405_k4": unseen_pairs,
        "dev52_k4": dev52_pairs,
        "Hard201_DS_Q38": [("deepseek", p) for p in hard201_pids],
        "BeyondAIME100_DS_Q38": [("deepseek", p) for p in beyond100_pids],
        "DS1017_117": [("ds1017", p) for p in ds1017_pids],
        "DS1017_GLM53_42": [("glm5_3", p) for p in ds_glm_pids],
    }
    gid_sets: dict[str, set[str]] = {}
    for sname, pairs in raw_defs.items():
        gids = _gids_from_cp(pairs)
        gid_sets[sname] = gids
        srcs = collections.Counter(str(by_c[c][p][0]["source"]) for c, p in pairs)
        subsets[sname] = {
            "n_cohort_problem_pairs": len(pairs),
            "n_unique_question_group_id": len(gids),
            "sources": dict(sorted(srcs.items())),
        }

    f200_rows = _load_jsonl(FROZEN200_PROBLEMS)
    f200_gids = {str(r["question_group_id"]) for r in f200_rows}
    gid_sets["track2_frozen200"] = f200_gids
    subsets["track2_frozen200"] = {
        "n_cohort_problem_pairs": len(f200_rows),
        "n_unique_question_group_id": len(f200_gids),
        "sources": dict(sorted(collections.Counter(str(r["source"]) for r in f200_rows).items())),
    }

    names = list(subsets.keys())
    matrix = {a: {b: len(gid_sets[a] & gid_sets[b]) for b in names} for a in names}
    return {"subsets": subsets, "question_group_id_overlap_matrix": matrix}


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# RiCL-woDAG v2 · Phase 0 (#62) 零成本纠偏体检与决胜离线审计报告",
        "",
        f"- **审计耗时**: `{report['elapsed_s']}s` | **新增 API 费用**: `$0.00`",
        f"- **无泄漏 Stage 2A 维度**: `16` 维纯单轨迹特征（已移除 `z_prm_last_within_prob`、`z_prm_geo_within_prob`）",
        "- **因果前缀聚类**: Tier 1 (`K=2`) / Tier 2 (`K=4`) / Tier 3 (`K=8`) 严格仅在已观察前缀内聚类与打分",
        "- **统计口径统一**: 全 `n_draws=100` 逐 draw 精确调和数加权 `AURC`（无 20-draw 近似） + 保守有限重采样 $p$ 值（`n_boot=2000`）",
        "",
        "---",
        "",
        "## 1. Block A · 无泄漏验证器全协议横评",
        "",
        "### 1.1 Trace AUROC 与全票错检出 CW/CR AUROC",
        "",
        "| 验证器 | Proto1 BeyondAIME Trace | Proto1 BeyondAIME CW/CR (n=149,w=11) | Proto2 Pooled K4 Trace (n=1930) | Proto2 CW/CR (n=361,w=28) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    p1_tr = report["block_a"]["proto1_trace_cwcr"]
    p2_tr = report["block_a"]["proto2_pooled_k4_trace_cwcr"]
    for v in VERIFIER_ORDER:
        lines.append(
            f"| `{v}` | {p1_tr['trace_auroc'][v]:.4f} | {p1_tr['cw_cr_auroc'][v]:.4f} | {p2_tr['trace_auroc'][v]:.4f} | {p2_tr['cw_cr_auroc'][v]:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 1.2 单家族选择与风险排序（`WinSum_over_K` vs `CARE` 均在 JSON 中，下表展示锁定 `WinSum_over_K`）",
            "",
            "| 验证器 | BeyondAIME SF200 (Acc / AURC) | all493 (Acc / AURC) | unseen405 (Acc / AURC) | DS-1017 K=8 (Acc / AURC / AUROC) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    sf_p1 = report["block_a"]["proto1_beyond_sf200_wsk"]["methods"]
    sf_493 = report["block_a"]["proto2_all493_wsk"]["methods"]
    sf_u405 = report["block_a"]["proto2_unseen405_wsk"]["methods"]
    sf_ds = report["block_a"]["proto2_ds1017_wsk"]["methods"]
    lines.append(
        f"| `Maj@K_CARE` | {sf_p1['Maj@K_CARE']['acc']:.4f} / {sf_p1['Maj@K_CARE']['aurc']:.5f} | "
        f"{sf_493['Maj@K_CARE']['acc']:.4f} / {sf_493['Maj@K_CARE']['aurc']:.5f} | "
        f"{sf_u405['Maj@K_CARE']['acc']:.4f} / {sf_u405['Maj@K_CARE']['aurc']:.5f} | "
        f"{sf_ds['SC_CARE']['acc']:.4f} / {sf_ds['SC_CARE']['aurc']:.5f} / {sf_ds['SC_CARE']['auroc']:.4f} |"
    )
    for bname in ("CISC", "Self_RISC", "Cross_RISC_GLM"):
        if bname in sf_ds:
            lines.append(
                f"| `{bname}` | - | - | - | {sf_ds[bname]['acc']:.4f} / {sf_ds[bname]['aurc']:.5f} / {sf_ds[bname]['auroc']:.4f} |"
            )
    for v in VERIFIER_ORDER:
        lines.append(
            f"| `{v}` | {sf_p1[v]['acc']:.4f} / {sf_p1[v]['aurc']:.5f} | "
            f"{sf_493[v]['acc']:.4f} / {sf_493[v]['aurc']:.5f} | "
            f"{sf_u405[v]['acc']:.4f} / {sf_u405[v]['aurc']:.5f} | "
            f"{sf_ds[v]['acc']:.4f} / {sf_ds[v]['aurc']:.5f} / {sf_ds[v]['auroc']:.4f} |"
        )

    lines.extend(["", "---", "", "## 2. Block B · 决胜本地对照（异构 vs. 仅验证器 vs. 无门控早停 vs. 验证器简化对比）", ""])
    for ds_key in ("Hard201", "BeyondAIME100", "DS1017_GLM53"):
        d = report["block_b"][ds_key]
        m = d["methods"]
        lines.extend(
            [
                f"### 2.{ds_key} (`N={d['n_problems']}`, `Pass@8={d['pass_at_8_oracle']:.4f}`)",
                "",
                "| 方法 | avg_k | avg_tok | Acc | AURC | AUROC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k in m:
            au_s = f"{m[k]['auroc']:.4f}" if m[k]["auroc"] is not None else "N/A"
            lines.append(f"| `{k}` | {m[k]['avg_k']:.2f} | {m[k]['avg_tok']:.1f} | {m[k]['acc']:.4f} | {m[k]['aurc']:.5f} | {au_s} |")
        lines.append("")
        if "Stage2B_ep1_vs_Hybrid_Tri_16d" in d["paired_bootstrap_B_minus_A"]:
            cmp_2b_tri = d["paired_bootstrap_B_minus_A"]["Stage2B_ep1_vs_Hybrid_Tri_16d"]
            lines.append(
                f"- **核心简化决策对比 (`Stage2B_ep1 - Hybrid_Tri_16d`)**: "
                f"`dAcc={cmp_2b_tri['acc']['diff_B_minus_A']:+.5f}` (95% CI [{cmp_2b_tri['acc']['ci_low']:+.5f}, {cmp_2b_tri['acc']['ci_high']:+.5f}], `p={cmp_2b_tri['acc']['p_value_display']}`), "
                f"`dAURC={cmp_2b_tri['aurc']['diff_B_minus_A']:+.5f}` (95% CI [{cmp_2b_tri['aurc']['ci_low']:+.5f}, {cmp_2b_tri['aurc']['ci_high']:+.5f}], `p={cmp_2b_tri['aurc']['p_value_display']}`), "
                f"`dTok={cmp_2b_tri['tokens']['diff_B_minus_A']:+.1f}`"
            )
        diag = d["routing_diagnostics"]
        lines.append(
            f"- **无门控早停异构双错共振风险 (`Adap2to4to8_Ungated_SC`)**: Tier 1 触发率 `{diag['ungated_tier1_exit_rate']:.2%}`, "
            f"Tier 1 出口错误率 `{diag['ungated_tier1_double_wrong_rate_of_exits']:.2%}` (占全题 `{diag['ungated_tier1_double_wrong_rate_overall']:.2%}`)"
        )
        for v in ("Hybrid_Tri_16d", "Stage2B_ep1"):
            if v in diag["gated"]:
                g = diag["gated"][v]
                lines.append(
                    f"- **门控路由 (`RiCL_woDAG_v2+{v}`)**: Tier1={g['tier1_exit_rate']:.2%}, Tier2={g['tier2_exit_rate']:.2%}, Tier3={g['tier3_exit_rate']:.2%}; "
                    f"Tier 1 出口错误率 `{g['tier1_double_wrong_rate_of_exits']:.2%}` (占全题 `{g['tier1_double_wrong_rate_overall']:.2%}`)"
                )
        lines.append("")

    lines.extend(["---", "", "## 3. Block C · 同答案选择下的置信度公式消融", ""])
    for ds_key, cdict in report["block_c_confidence_ablation"].items():
        lines.append(f"### {ds_key}")
        lines.append("| 置信度公式 | Acc | AURC | Risk@80% | AUROC |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for rule, st in cdict["methods"].items():
            lines.append(f"| `{rule}` | {st['acc']:.4f} | {st['aurc']:.5f} | {st['risk80']} | {st['auroc']} |")
        wsk_cmp = cdict["comparisons"]["WinSum_over_K_vs_CARE"]
        lines.append(
            f"- `WinSum_over_K - CARE`: `dAURC={wsk_cmp['aurc']['diff_B_minus_A']:+.5f}` "
            f"(95% CI [{wsk_cmp['aurc']['ci_low']:+.5f}, {wsk_cmp['aurc']['ci_high']:+.5f}], `p={wsk_cmp['aurc']['p_value_display']}`)"
        )
        lines.append("")

    lines.extend(["---", "", "## 4. Block D · 统一题组映射与集合重叠矩阵（`question_group_id`）", ""])
    ov = report["block_d_overlap"]
    lines.append("| 子集名称 | 样本对数 | 唯一 `question_group_id` | 来源分布 |")
    lines.append("| :--- | :---: | :---: | :--- |")
    for sname, sinfo in ov["subsets"].items():
        lines.append(f"| `{sname}` | {sinfo['n_cohort_problem_pairs']} | {sinfo['n_unique_question_group_id']} | `{sinfo['sources']}` |")
    lines.append("")
    names = list(ov["subsets"].keys())
    lines.append("| `question_group_id` 交集 | " + " | ".join(f"`{n}`" for n in names) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in names) + " |")
    for a in names:
        lines.append("| `" + a + "` | " + " | ".join(str(ov["question_group_id_overlap_matrix"][a][b]) for b in names) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = _load_jsonl(GATE0A_DIR / "gate0a_meta.jsonl")
    s0 = {d["trace_key"]: d for d in _load_jsonl(GATE0A_DIR / "gate0a_scores.jsonl")}
    s2b_oof = {d["trace_key"]: d for d in _load_jsonl(STAGE2_DIR / "stage2b_oof5_scores.jsonl")}
    s2b_p1 = {d["trace_key"]: d for d in _load_jsonl(STAGE2_DIR / "stage2b_protocol1_scores.jsonl")}
    folds = json.loads((STAGE2_DIR / "folds_5.json").read_text(encoding="utf-8"))

    # Refit leak-free 16D Stage 2A
    s2a_oof, s2a_p1, s2a_meta = _build_stage2a_16d(meta, s0, folds)
    print(f"[phase0] Stage2A 16d refit done ({time.time() - t0:.1f}s)", flush=True)

    hv_stage0 = HybridVerifier(HybridVerifierConfig(mode="stage0_last"))
    hv_stage2a = HybridVerifier(HybridVerifierConfig(mode="stage2a"))
    hv_stage2b = HybridVerifier(HybridVerifierConfig(mode="stage2b_ep1"))
    hv_dual = HybridVerifier(HybridVerifierConfig(mode="dual_zero_param"))
    hv_tri = HybridVerifier(HybridVerifierConfig(mode="tri_zero_param"))

    s2b_oof_ep1 = {k: float(d["ep1_prob"]) for k, d in s2b_oof.items()}
    s2b_p1_ep1 = {k: float(d["ep1_prob"]) for k, d in s2b_p1.items()}
    oof_maps = {
        "Stage0_last": hv_stage0.score_map(stage0_scores=s0, stage2a_probs=s2a_oof, stage2b_probs=s2b_oof_ep1),
        "Stage2A_16d": hv_stage2a.score_map(stage0_scores=s0, stage2a_probs=s2a_oof, stage2b_probs=s2b_oof_ep1),
        "Stage2B_ep1": hv_stage2b.score_map(stage0_scores=s0, stage2a_probs=s2a_oof, stage2b_probs=s2b_oof_ep1),
        "Dual_2A16_2Bep1": hv_dual.score_map(stage0_scores=s0, stage2a_probs=s2a_oof, stage2b_probs=s2b_oof_ep1),
        "Hybrid_Tri_16d": hv_tri.score_map(stage0_scores=s0, stage2a_probs=s2a_oof, stage2b_probs=s2b_oof_ep1),
        "Stage2B_ep2": {k: float(d["ep2_prob"]) for k, d in s2b_oof.items()},
    }
    p1_maps = {
        "Stage0_last": hv_stage0.score_map(stage0_scores=s0, stage2a_probs=s2a_p1, stage2b_probs=s2b_p1_ep1),
        "Stage2A_16d": hv_stage2a.score_map(stage0_scores=s0, stage2a_probs=s2a_p1, stage2b_probs=s2b_p1_ep1),
        "Stage2B_ep1": hv_stage2b.score_map(stage0_scores=s0, stage2a_probs=s2a_p1, stage2b_probs=s2b_p1_ep1),
        "Dual_2A16_2Bep1": hv_dual.score_map(stage0_scores=s0, stage2a_probs=s2a_p1, stage2b_probs=s2b_p1_ep1),
        "Hybrid_Tri_16d": hv_tri.score_map(stage0_scores=s0, stage2a_probs=s2a_p1, stage2b_probs=s2b_p1_ep1),
        "Stage2B_ep2": {k: float(d["ep2_prob"]) for k, d in s2b_p1.items()},
    }

    # Block A: Trace AUROC, CW/CR, and single-family selection/risk under both WinSum_over_K & CARE
    block_a = {
        "stage2a_16d_fit_info": s2a_meta,
        "proto1_trace_cwcr": _eval_trace_and_cwcr(meta, p1_maps, cohorts=("deepseek", "qwen3_8", "glm5_3"), filter_fn=lambda r: r["source"] == "beyondaime"),
        "proto2_pooled_k4_trace_cwcr": _eval_trace_and_cwcr(meta, oof_maps, cohorts=("deepseek", "qwen3_8", "glm5_3"), filter_fn=lambda r: True),
        "proto1_beyond_sf200_wsk": _eval_single_family_slice(meta, p1_maps, ("deepseek", "qwen3_8", "glm5_3"), lambda r: r["source"] == "beyondaime", conf_rule="WinSum_over_K"),
        "proto1_beyond_sf200_care": _eval_single_family_slice(meta, p1_maps, ("deepseek", "qwen3_8", "glm5_3"), lambda r: r["source"] == "beyondaime", conf_rule="CARE"),
        "proto2_all493_wsk": _eval_single_family_slice(meta, oof_maps, ("deepseek", "qwen3_8", "glm5_3"), lambda r: True, conf_rule="WinSum_over_K"),
        "proto2_all493_care": _eval_single_family_slice(meta, oof_maps, ("deepseek", "qwen3_8", "glm5_3"), lambda r: True, conf_rule="CARE"),
        "proto2_unseen405_wsk": _eval_single_family_slice(meta, oof_maps, ("deepseek", "qwen3_8", "glm5_3"), lambda r: not r["in_dev52"], conf_rule="WinSum_over_K"),
        "proto2_unseen405_care": _eval_single_family_slice(meta, oof_maps, ("deepseek", "qwen3_8", "glm5_3"), lambda r: not r["in_dev52"], conf_rule="CARE"),
        "proto2_ds1017_wsk": _eval_ds1017(meta, oof_maps, conf_rule="WinSum_over_K"),
        "proto2_ds1017_care": _eval_ds1017(meta, oof_maps, conf_rule="CARE"),
    }
    print(f"[phase0] Block A done ({time.time() - t0:.1f}s)", flush=True)

    # Group pools for Block B & C
    by_c_pid: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c_pid[str(r["cohort"])][str(r["problem_id"])].append(r)
    hard201_pids = sorted(set(by_c_pid["deepseek"]) & set(by_c_pid["qwen3_8"]))
    beyond100_pids = [p for p in hard201_pids if by_c_pid["deepseek"][p][0]["source"] == "beyondaime"]
    ds_glm_pids = sorted(set(by_c_pid["ds1017"]) & set(by_c_pid["glm5_3"]))

    b_hard201 = _run_decisive_hetero_suite(
        "Hard201", hard201_pids, by_c_pid["deepseek"], by_c_pid["qwen3_8"], fam_a_label="DS", fam_b_label="Q38", wmaps=oof_maps
    )
    print(f"[phase0] Block B Hard201 done ({time.time() - t0:.1f}s)", flush=True)
    b_beyond100 = _run_decisive_hetero_suite(
        "BeyondAIME100", beyond100_pids, by_c_pid["deepseek"], by_c_pid["qwen3_8"], fam_a_label="DS", fam_b_label="Q38", wmaps=p1_maps
    )
    print(f"[phase0] Block B BeyondAIME100 done ({time.time() - t0:.1f}s)", flush=True)
    b_dsglm = _run_decisive_hetero_suite(
        "DS1017_GLM53", ds_glm_pids, by_c_pid["ds1017"], by_c_pid["glm5_3"], fam_a_label="DS1017", fam_b_label="GLM53", wmaps=oof_maps
    )
    print(f"[phase0] Block B DS1017_GLM53 done ({time.time() - t0:.1f}s)", flush=True)

    # Strip internal _pooled_items before serializing JSON
    for blk in (b_hard201, b_beyond100, b_dsglm):
        blk.pop("_pooled_items", None)

    block_b = {
        "Hard201": b_hard201,
        "BeyondAIME100": b_beyond100,
        "DS1017_GLM53": b_dsglm,
    }

    # Block C: Confidence rule ablation under fixed routing & answer selection
    block_c = {
        "Hard201_Hybrid_Tri_16d": _eval_confidence_ablation(hard201_pids, by_c_pid["deepseek"], by_c_pid["qwen3_8"], oof_maps["Hybrid_Tri_16d"]),
        "Hard201_Stage2B_ep1": _eval_confidence_ablation(hard201_pids, by_c_pid["deepseek"], by_c_pid["qwen3_8"], oof_maps["Stage2B_ep1"]),
        "BeyondAIME100_Hybrid_Tri_16d": _eval_confidence_ablation(beyond100_pids, by_c_pid["deepseek"], by_c_pid["qwen3_8"], p1_maps["Hybrid_Tri_16d"]),
        "BeyondAIME100_Stage2B_ep1": _eval_confidence_ablation(beyond100_pids, by_c_pid["deepseek"], by_c_pid["qwen3_8"], p1_maps["Stage2B_ep1"]),
        "DS1017_GLM53_Hybrid_Tri_16d": _eval_confidence_ablation(ds_glm_pids, by_c_pid["ds1017"], by_c_pid["glm5_3"], oof_maps["Hybrid_Tri_16d"]),
        "DS1017_GLM53_Stage2B_ep1": _eval_confidence_ablation(ds_glm_pids, by_c_pid["ds1017"], by_c_pid["glm5_3"], oof_maps["Stage2B_ep1"]),
    }

    # Block D: Subset overlap matrix
    block_d = _compute_subset_overlap_matrix(meta)

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "block_a": block_a,
        "block_b": block_b,
        "block_c_confidence_ablation": block_c,
        "block_d_overlap": block_d,
    }
    json_path = OUT_DIR / "phase0_audit_report.json"
    md_path = OUT_DIR / "PHASE0_AUDIT_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Phase 0 audit complete in {report['elapsed_s']}s -> {json_path}")


if __name__ == "__main__":
    main()
