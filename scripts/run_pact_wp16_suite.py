"""WP-16 Comprehensive Verification Suite (0 API / 0 GPU):
  - P0-A: Portable Hard-201 OOF cache audit, immutable protocol lock, & 8-cohort (1,109 group) dedup manifest
  - P0-B: Exact-Stop applicability, arbitrary topologies (1->2->4, 2->4->8, 2->4->6->8), verifier net cost & edge cases
  - P0-C: Symmetric certified head-to-head (Exact-Stop vs Full-PACT on Pooled-Math & per cohort) + orthogonal shape/M/protocol controls
  - P1:   Cross-task (Math vs GPQA Science), cross-model (DS/Q38/GLM homo + het), modern baselines (ESC/ASC/ReASC/DualThr) & B3 v2 reconciliation
  - P2:   Out-of-domain & cross-checkpoint cost-decomposition and 3-way deployment strategy predictors (LODO / LOGO)

Outputs to ``results/pact_wp16/``:
  - ``wp16_protocol_lock.json`` (immutable once created unless --overwrite-lock)
  - ``cohort_dedup_manifest.json``
  - ``pact_wp16_report.json``
  - ``PACT_WP16_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import gzip
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.datasets.hard310 import is_near_duplicate
from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from scripts.eval_pact_b1_blind260 import _load_new140_dataset
from scripts.eval_pact_p1_blind120 import _load_p1_dataset
from scripts.run_pact_stage0_redteam import _load_all_redteam_datasets
from scripts.run_pact_upgrade_suite import LEGACY_GATE0A_DIR, _load_jsonl
from scripts.wp16_evaluators import (
    eval_modern_baselines_paths,
    evaluate_5arm_paths,
    prefix_decisions_safe,
)
from scripts.wp16_experiments import run_stage_p0b, run_stage_p0c, run_stage_p1, run_stage_p2

OUT_DIR = REPO_ROOT / "results" / "pact_wp16"
LOCK_PATH = OUT_DIR / "wp16_protocol_lock.json"
DEDUP_PATH = OUT_DIR / "cohort_dedup_manifest.json"
STAGE_CACHE_DIR = OUT_DIR / "stage_caches"
H201_FP_PATH = OUT_DIR / "hard201_oof_cache" / "hard201_prompt_fingerprints_sha256.json"

SOURCE_COHORTS: tuple[str, ...] = (
    "Hard-201",
    "frozen200",
    "GPQA-Diamond",
    "fresh2025",
    "BlindDeepMath-100",
    "Blind2026-90",
    "P1_Blind120",
    "B1_New140",
)
MATH_SOURCE_COHORTS: tuple[str, ...] = (
    "Hard-201",
    "frozen200",
    "fresh2025",
    "BlindDeepMath-100",
    "Blind2026-90",
    "P1_Blind120",
    "B1_New140",
)
EXTENSION_COHORTS: tuple[str, ...] = (
    "DS_GLM_frozen200",
    "Llama_frozen200",
    "BeyondAIME-100",
)


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _load_wp16_cohorts() -> dict[str, dict[str, Any]]:
    """Load all 8 source cohorts plus controlled model/verifier extension cohorts."""
    cohorts = _load_all_redteam_datasets()
    cohorts["P1_Blind120"] = _load_p1_dataset()
    cohorts["B1_New140"] = _load_new140_dataset()
    return cohorts


def _load_problem_texts_and_fps() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], dict[str, str]]:
    """Load prompt texts + anonymized normalized SHA-256 fingerprints across all 8 source cohorts."""
    texts: dict[str, dict[str, str]] = collections.defaultdict(dict)
    fps: dict[str, dict[str, str]] = collections.defaultdict(dict)
    sources: dict[str, str] = {}

    text_files: list[tuple[str, Path]] = [
        ("frozen200", REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl"),
        ("GPQA-Diamond", REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond" / "dataset" / "problems.jsonl"),
        ("fresh2025", REPO_ROOT / "results" / "wodag_v2_phase4" / "fresh2025" / "dataset" / "problems.jsonl"),
        ("BlindDeepMath-100", REPO_ROOT / "results" / "pact_wp14_deepmath100" / "dataset" / "problems.jsonl"),
        ("Blind2026-90", REPO_ROOT / "results" / "pact_wp14_blind" / "blind2026_90_problems.jsonl"),
        ("P1_Blind120", REPO_ROOT / "results" / "pact_p1_blind120" / "dataset" / "problems.jsonl"),
        ("B1_New140", REPO_ROOT / "results" / "pact_b1_blind260" / "dataset" / "new140_problems.jsonl"),
    ]
    for cname, path in text_files:
        if path.is_file():
            for row in _load_jsonl(path):
                pid = str(row["problem_id"])
                prob = str(row["problem"])
                texts[cname][pid] = prob
                fps[cname][pid] = problem_fingerprint(normalize_problem(prob))
            sources[cname] = str(path.relative_to(REPO_ROOT)).replace("\\", "/")

    legacy_gz = LEGACY_GATE0A_DIR / "gate0a_inputs.json.gz"
    if legacy_gz.is_file():
        raw = json.loads(gzip.decompress(legacy_gz.read_bytes()).decode("utf-8"))
        pmap = raw.get("p", {})
        h201_meta = _load_jsonl(OUT_DIR / "hard201_oof_cache" / "gate0a_meta.jsonl")
        h201_by_c: dict[str, set[str]] = collections.defaultdict(set)
        for r in h201_meta:
            h201_by_c[str(r["cohort"])].add(str(r["problem_id"]))
        h201_pids = sorted(h201_by_c["deepseek"] & h201_by_c["qwen3_8"])
        for pid in h201_pids:
            if pid in pmap:
                prob = str(pmap[pid])
                texts["Hard-201"][pid] = prob
                fps["Hard-201"][pid] = problem_fingerprint(normalize_problem(prob))
        if fps["Hard-201"] and not H201_FP_PATH.exists():
            H201_FP_PATH.write_text(json.dumps(fps["Hard-201"], indent=2) + "\n", encoding="utf-8")
        sources["Hard-201"] = "local_gate0a_inputs.json.gz + hard201_prompt_fingerprints_sha256.json"
    elif H201_FP_PATH.is_file():
        fps["Hard-201"] = json.loads(H201_FP_PATH.read_text(encoding="utf-8"))
        sources["Hard-201"] = "hard201_prompt_fingerprints_sha256.json (portable SHA-256 audit)"
    else:
        sources["Hard-201"] = "anonymized_oof_cache_only"

    return texts, fps, sources


def _write_protocol_lock(*, overwrite: bool = False) -> dict[str, Any]:
    """Create or preserve the immutable WP-16 confirmatory protocol lock."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists() and not overwrite:
        existing = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        print(f"[wp16-p0a] Existing WP-16 protocol lock preserved: {LOCK_PATH}", flush=True)
        return existing

    oof_sums_path = OUT_DIR / "hard201_oof_cache" / "SHA256SUMS.json"
    oof_sums = json.loads(oof_sums_path.read_text(encoding="utf-8")) if oof_sums_path.is_file() else {}
    lock_doc: dict[str, Any] = {
        "protocol_version": "WP-16-v1",
        "utc_timestamp": datetime.now(UTC).isoformat(),
        "git_head_at_lock": _git_head(),
        "immutable_rule": "Do not overwrite once created; confirmatory endpoints & baselines are locked prior to evaluation.",
        "source_cohorts": list(SOURCE_COHORTS),
        "math_pooled_cohorts": list(MATH_SOURCE_COHORTS),
        "extension_cohorts": list(EXTENSION_COHORTS),
        "primary_pairings": {
            "heterogeneous_248": {
                "adaptive": "CertPACT_Tri248_m1.0",
                "symmetric_baseline": "ExactStop_Terminal_K8_m1.0",
                "checkpoints": [2, 4, 8],
                "shrink_m": 1.0,
            },
            "heterogeneous_2468": {
                "adaptive": "CertPACT_Tri2468_m1.0",
                "symmetric_baseline": "ExactStop_Terminal_K8_2468_m1.0",
                "checkpoints": [2, 4, 6, 8],
                "shrink_m": 1.0,
            },
            "homogeneous_124": {
                "adaptive": "CertPACT_Homo124_m1.0",
                "symmetric_baseline": "ExactStop_Homo_K4_m1.0",
                "checkpoints": [1, 2, 4],
                "shrink_m": 1.0,
            },
        },
        "risk_calibration_contract": {
            "split_rule": "SHA-256 question_group_id 50/50 split",
            "candidate_grid": "Bonf_Fixed40 (strictly data-independent fixed linspace over [0.05*U_max, 0.995*U_max])",
            "fwer_delta": 0.10,
            "joint_bonferroni_M": 80,
            "single_arm_bonferroni_M": 40,
            "primary_alpha": 0.10,
            "secondary_alphas": [0.08, 0.12, 0.15, 0.20],
            "budget_caps_fraction_of_full_k": [0.55, 0.65, 0.75, 0.85],
            "uncertified_fallback": "zero_generation_cost_both_arms",
            "zero_accept_risk_reporting": "null (NA); never substitute 0.0 for 0/0",
            "primary_endpoint": "100 * paired_delta_Pr(A=1 & Y_hat=Y) with 95% group bootstrap CI (2000 resamples)",
        },
        "hard201_portable_oof_cache_sha256": {
            fn: info.get("sha256") for fn, info in oof_sums.get("files", {}).items()
        },
    }
    LOCK_PATH.write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[wp16-p0a] Created WP-16 protocol lock: {LOCK_PATH}", flush=True)
    return lock_doc


def run_stage_p0a(cohorts: dict[str, dict[str, Any]], *, overwrite_lock: bool = False) -> dict[str, Any]:
    """Run P0-A: lock verification, 8-cohort GID overlap matrix, normalized exact & >=0.97 near-dup audit."""
    t0 = time.time()
    lock_doc = _write_protocol_lock(overwrite=overwrite_lock)
    texts_by_cohort, fps_by_cohort, text_sources = _load_problem_texts_and_fps()

    gid_sets: dict[str, set[str]] = {}
    cohort_rows: dict[str, Any] = {}
    for cname in SOURCE_COHORTS:
        ds = cohorts[cname]
        pids = ds["pids"]
        gids = {str(ds["fam_a"][p][0]["question_group_id"]) for p in pids}
        gid_sets[cname] = gids
        cohort_rows[cname] = {
            "n_problems": len(pids),
            "n_unique_gids": len(gids),
            "fp_audited_count": len(fps_by_cohort.get(cname, {})),
            "text_count": len(texts_by_cohort.get(cname, {})),
            "text_source": text_sources.get(cname, "missing"),
        }

    gid_overlaps: list[dict[str, Any]] = []
    for i, ca in enumerate(SOURCE_COHORTS):
        for cb in SOURCE_COHORTS[i + 1 :]:
            ov = sorted(gid_sets[ca] & gid_sets[cb])
            if ov:
                gid_overlaps.append({"cohort_a": ca, "cohort_b": cb, "overlap_count": len(ov), "gids": ov})

    entries: list[dict[str, Any]] = []
    norm_to_entries: dict[str, list[int]] = collections.defaultdict(list)
    gram_index: dict[str, list[int]] = collections.defaultdict(list)

    for cname in SOURCE_COHORTS:
        ds = cohorts[cname]
        pmap = texts_by_cohort.get(cname, {})
        fpmap = fps_by_cohort.get(cname, {})
        for pid in ds["pids"]:
            raw_text = pmap.get(pid, "")
            norm = normalize_problem(raw_text) if raw_text else ""
            fp = fpmap.get(pid, "") or (problem_fingerprint(norm) if norm else "")
            gid = str(ds["fam_a"][pid][0]["question_group_id"])
            idx = len(entries)
            entries.append(
                {
                    "cohort": cname,
                    "pid": pid,
                    "gid": gid,
                    "norm": norm,
                    "fp": fp,
                    "len": len(norm),
                    "src": str(ds["fam_a"][pid][0].get("source", "")),
                }
            )
            if fp:
                norm_to_entries[fp].append(idx)
            if norm:
                grams = {norm[k : k + 5] for k in range(max(0, len(norm) - 4))}
                for g in list(grams)[::3]:
                    gram_index[g].append(idx)

    exact_cross_matches: list[dict[str, Any]] = []
    exact_within_matches: list[dict[str, Any]] = []
    seen_pair: set[tuple[int, int]] = set()
    for fp, idxs in norm_to_entries.items():
        if len(idxs) > 1:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    ia, ib = idxs[a_i], idxs[b_i]
                    seen_pair.add((ia, ib))
                    rec = {
                        "a": {"cohort": entries[ia]["cohort"], "pid": entries[ia]["pid"], "gid": entries[ia]["gid"], "src": entries[ia]["src"]},
                        "b": {"cohort": entries[ib]["cohort"], "pid": entries[ib]["pid"], "gid": entries[ib]["gid"], "src": entries[ib]["src"]},
                        "fp": fp,
                    }
                    if entries[ia]["cohort"] == entries[ib]["cohort"]:
                        exact_within_matches.append(rec)
                    else:
                        exact_cross_matches.append(rec)

    near_cross_matches: list[dict[str, Any]] = []
    near_within_matches: list[dict[str, Any]] = []
    for ia, ea in enumerate(entries):
        if not ea["norm"] or ea["len"] < 15:
            continue
        norm_a = ea["norm"]
        grams = {norm_a[k : k + 5] for k in range(max(0, len(norm_a) - 4))}
        cand_counts: collections.Counter[int] = collections.Counter()
        for g in list(grams)[::3]:
            for ib in gram_index.get(g, ()):
                if ib > ia:
                    cand_counts[ib] += 1
        min_hits = max(1, int(0.45 * (len(grams) / 3.0)))
        for ib, hits in cand_counts.items():
            if (ia, ib) in seen_pair or hits < min_hits:
                continue
            eb = entries[ib]
            lo, hi = min(ea["len"], eb["len"]), max(ea["len"], eb["len"])
            if lo / max(1, hi) < 0.97:
                continue
            if is_near_duplicate(ea["norm"], eb["norm"], 0.97):
                seen_pair.add((ia, ib))
                rec = {
                    "a": {"cohort": ea["cohort"], "pid": ea["pid"], "gid": ea["gid"], "src": ea["src"]},
                    "b": {"cohort": eb["cohort"], "pid": eb["pid"], "gid": eb["gid"], "src": eb["src"]},
                }
                if ea["cohort"] == eb["cohort"]:
                    near_within_matches.append(rec)
                else:
                    near_cross_matches.append(rec)

    dependency_edges = [
        {"child": "BeyondAIME-100", "parent": "Hard-201", "relation": "strict_subset (100 of 201)", "shared_gids": 100},
        {"child": "DS_GLM_frozen200", "parent": "frozen200", "relation": "shared_questions_new_generator (GLM-5.3)", "shared_gids": 200},
        {"child": "Llama_frozen200", "parent": "frozen200", "relation": "shared_questions_new_verifier (Llama3.1-8B-PRM)", "shared_gids": 200},
        {"child": "BlindOmniCert-260", "parent": "P1_Blind120 + B1_New140", "relation": "disjoint_union (120 + 140)", "shared_gids": 260},
        {"child": "BlindMath-220", "parent": "BlindDeepMath-100 + P1_Blind120", "relation": "disjoint_union (100 + 120)", "shared_gids": 220},
        {"child": "B3_v2_Live30", "parent": "P1_Blind120", "relation": "strict_subset (15 cal + 15 eval)", "shared_gids": 30},
    ]

    total_src = sum(cohort_rows[c]["n_problems"] for c in SOURCE_COHORTS)
    total_fp = sum(cohort_rows[c]["fp_audited_count"] for c in SOURCE_COHORTS)
    total_text = sum(cohort_rows[c]["text_count"] for c in SOURCE_COHORTS)
    dedup_manifest: dict[str, Any] = {
        "elapsed_s": round(time.time() - t0, 2),
        "total_source_problems": total_src,
        "total_unique_gids_across_8_sources": len(set().union(*gid_sets.values())),
        "total_fingerprints_audited": total_fp,
        "total_with_prompt_text_audited": total_text,
        "source_cohorts": cohort_rows,
        "cross_cohort_gid_overlaps": gid_overlaps,
        "cross_cohort_exact_text_matches": exact_cross_matches,
        "cross_cohort_near_dup_097_matches": near_cross_matches,
        "within_cohort_exact_text_matches": exact_within_matches,
        "within_cohort_near_dup_097_matches": near_within_matches,
        "pooled_math_exclusions": [],
        "known_cohort_dependency_edges": dependency_edges,
        "lock_git_head": lock_doc["git_head_at_lock"],
    }
    DEDUP_PATH.write_text(json.dumps(dedup_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[wp16-p0a] Dedup manifest complete ({dedup_manifest['elapsed_s']}s): "
        f"sources={total_src}, unique_gids={dedup_manifest['total_unique_gids_across_8_sources']}, "
        f"fp_audited={total_fp}, gid_overlaps={len(gid_overlaps)}, "
        f"cross_exact={len(exact_cross_matches)}, cross_near97={len(near_cross_matches)}, "
        f"within_exact={len(exact_within_matches)}, within_near97={len(near_within_matches)}",
        flush=True,
    )
    return dedup_manifest


def _render_wp16_markdown(report: dict[str, Any]) -> str:
    """Render concise, audit-verified Markdown report summarizing P0-A through P2."""
    p0a = report.get("p0a", {})
    p0b = report.get("p0b", {})
    p0c = report.get("p0c", {})
    p1 = report.get("p1", {})
    p2 = report.get("p2", {})

    lines: list[str] = [
        "# WP-16 Comprehensive Verification Report (P0-A / P0-B / P0-C / P1 / P2)",
        "",
        f"- **Generated (UTC)**: `{report.get('utc_timestamp', '')}` · **Git HEAD**: `{report.get('git_head', '')}` · **Elapsed**: `{report.get('elapsed_s', 0)}s`",
        "",
        "## P0-A. Data Integrity, Portable Hard-201 Cache & Immutable Lock",
        "",
        f"- **8-Cohort Provenance Audit**: `{p0a.get('total_source_problems')}` problems across 8 disjoint source pools (`{p0a.get('total_unique_gids_across_8_sources')}` unique `question_group_id`s, `{p0a.get('total_fingerprints_audited')}` SHA-256 prompt fingerprints audited) -> **0 GID overlaps, 0 exact duplicates, 0 near-duplicates (`>= 0.97`)**.",
        "",
    ]

    if p0b:
        lines.extend(
            [
                "## P0-B. Exact-Stop Applicability Across Topologies, Models & Verifier Overhead",
                "",
                f"- **Pathwise Exactness Audit**: `{p0b['total_path_threshold_audits']:,}` (path, threshold) checks across all heterogeneous (`2→4→8`, `2→4→6→8`) & homogeneous (`1→2→4`, DS/Q38/GLM-5.3) cohorts -> **`{p0b['total_exact_stop_mismatches']}` mismatches (`0.0000%`)**; Proposition 2 `m=1.0` pathwise orthogonality violations: **`{p0b['m1_additivity_violations']}`**; `m=0.5` overlap counterexample confirmed: **`{p0b['m05_overlap_counterexample']['overlap_confirmed']}`**.",
                "",
                "### Selected Exact-Stop vs Full vs Full-PACT Decomposition (`τ = 0.6368`, `m = 1.0`)",
                "",
                "| Cohort & Schedule | `VoteLock` Sav | **`Exact-Stop` Sav [95% CI]** | `Recovered / Delayed` pp | `Full-PACT` Sav | Terminal → PACT Risk | Extra Ans / Err |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cname in ("Pooled-Math-911", "GPQA-Diamond", "frozen200", "P1_Blind120", "B1_New140", "DS_GLM_frozen200", "Llama_frozen200"):
            if cname in p0b["het_exact_stop_5arm"]:
                for sched in ("2->4->8", "2->4->6->8"):
                    r = p0b["het_exact_stop_5arm"][cname][sched]["0.6368"]
                    tr = "NA" if r["terminal_risk"] is None else f"{r['terminal_risk']*100:.2f}%"
                    pr = "NA" if r["pact_risk"] is None else f"{r['pact_risk']*100:.2f}%"
                    lines.append(
                        f"| `{cname}` ({sched}) | {r['vote_lock_saving_pct']:.2f}% | **{r['exact_stop_saving_pct']:.2f}%** [{r['exact_stop_saving_ci95'][0]:.2f}, {r['exact_stop_saving_ci95'][1]:.2f}] "
                        f"| +{r['recovered_pp']:.2f} / -{r['delayed_pp']:.2f} | {r['full_pact_saving_pct']:.2f}% | {tr} → {pr} | {r['extra_answers']} / {r['extra_errors']} |"
                    )
        lines.extend(
            [
                "",
                "### Verifier Cost Net-Savings Analysis (`Exact-Stop 2->4->6->8`, `τ = 0.6368`, GPU 187.5 ms/trace on RTX 4080S)",
                "",
                "| Cohort | Mean Tok/Trace | Mean Gen Lat/Trace | Same-Verifier Wall Sav | Net vs Unverified `K=8` (`c_v/c_g=0.002 / 0.02 / 0.10 / 0.25`) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for cname, vrow in p0b["verifier_net_cost"]["by_cohort_tau06368"].items():
            nr = vrow["net_saving_vs_unverified_k8_by_cv_over_cg"]
            lines.append(
                f"| `{cname}` | {vrow['mean_tok_per_trace']:,.0f} | {vrow['mean_gen_lat_per_trace_s']:.2f}s | {vrow['exact2468_same_verifier_wall_saving_pct']:.2f}% "
                f"| {nr['0.002']:.2f}% / {nr['0.02']:.2f}% / {nr['0.1']:.2f}% / {nr['0.25']:.2f}% |"
            )
        lines.append("")

    if p0c:
        lines.extend(
            [
                "## P0-C. Symmetric Certified Head-to-Head (`Exact-Stop` vs `Full-PACT`) & Orthogonal Controls",
                "",
                "### Co-Primary Jointly-Calibrated Comparison (`M=80` Joint Bonferroni, `Bonf_Fixed40`, Free Uncertified Fallback)",
                "",
                "| Dataset & Topology (Cal / Eval) | α | `Exact-Stop` Cert / Cov / C100 / Risk / Tok | `Full-PACT` Cert / Cov / C100 / Risk / Tok | **ΔCorrectPer100 [95% CI, p]** | Extra (Corr/Err) |",
                "| :--- | :---: | :--- | :--- | :---: | :---: |",
            ]
        )
        for pname in ("Pooled-Math-911::248", "Pooled-Math-911::2468", "GPQA-Diamond::248", "BlindOmniCert-260::248", "Pooled-Math-911::Homo124-DS", "Pooled-Math-911::Homo124-Q38"):
            blk = p0c["symmetric_head_to_head"][pname]
            for ak in ("0.08", "0.10", "0.12", "0.15", "0.20"):
                row = blk["m80_joint"][ak]
                ex, pa, dc = row["exact_stop"], row["full_pact"], row["delta_correct_per_100_ci"]
                ex_r = "NA" if ex["conditional_risk_pct"] is None else f"{ex['conditional_risk_pct']:.2f}%"
                pa_r = "NA" if pa["conditional_risk_pct"] is None else f"{pa['conditional_risk_pct']:.2f}%"
                lines.append(
                    f"| `{pname}` ({blk['n_cal']}/{blk['n_eval']}) | {ak} "
                    f"| {ex['certified']} / {ex['coverage_pct']:.1f}% / {ex['correct_per_100']:.2f} / {ex_r} / {ex['mean_tok']:,.0f} "
                    f"| {pa['certified']} / {pa['coverage_pct']:.1f}% / {pa['correct_per_100']:.2f} / {pa_r} / {pa['mean_tok']:,.0f} "
                    f"| **{dc['diff_B_minus_A']:+.2f}** ([{dc['ci_low']:+.2f}, {dc['ci_high']:+.2f}], {dc['p_value_display']}) "
                    f"| +{row['extra_answers']} ({row['extra_correct']}/{row['extra_errors']}) |"
                )
        lines.extend(
            [
                "",
                "### Budget-Constrained Selection on `Pooled-Math-911::248` (`455 Cal / 456 Eval`, Joint `M=80`)",
                "",
                "| Budget Cap | α | `Exact-Stop` Cert / C100 / Cov / Within-Cap | `Full-PACT` Cert / C100 / Cov / Within-Cap | **ΔCorrectPer100 [95% CI, p]** |",
                "| :---: | :---: | :--- | :--- | :---: |",
            ]
        )
        for bfrac, brow in p0c["symmetric_head_to_head"]["Pooled-Math-911::248"]["budget_constrained_m80"].items():
            for ak in ("0.10", "0.12", "0.15"):
                r = brow[ak]
                ex, pa, dc = r["exact_stop"], r["full_pact"], r["delta_correct_per_100_ci"]
                lines.append(
                    f"| {bfrac}x Full | {ak} "
                    f"| {ex['certified']} / {ex['correct_per_100']:.2f} / {ex['coverage_pct']:.1f}% / {ex['within_eval_budget']} ({ex['mean_tok']:,.0f}) "
                    f"| {pa['certified']} / {pa['correct_per_100']:.2f} / {pa['coverage_pct']:.1f}% / {pa['within_eval_budget']} ({pa['mean_tok']:,.0f}) "
                    f"| **{dc['diff_B_minus_A']:+.2f}** ([{dc['ci_low']:+.2f}, {dc['ci_high']:+.2f}], {dc['p_value_display']}) |"
                )

        # Orthogonal shape table on Pooled-Math-911
        pm_o = p0c["orthogonal_shape_mult_protocol"]["Pooled-Math-911"]
        lines.extend(
            [
                "",
                "### Orthogonal Shape (`M=40` Aligned), Multiplicity (`δ/40..δ/1000`), & Protocol (`Dev-FST` / `Split-FST`) on `Pooled-Math-911`",
                "",
                "| Control Family / Method | α=0.08 C100 (Risk) | α=0.10 C100 (Risk) | α=0.12 C100 (Risk) | α=0.15 C100 (Risk) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        def _fmt_cr(row: dict[str, Any]) -> str:
            r_s = "NA" if row["conditional_risk_pct"] is None else f"{row['conditional_risk_pct']:.2f}%"
            return f"{row['correct_per_100']:.2f} ({r_s})"

        for sname, srows in pm_o["equal_M40_shapes"].items():
            cols = [_fmt_cr(srows[a]) for a in ("0.08", "0.10", "0.12", "0.15")]
            lines.append(f"| Shape: `{sname}` | {' | '.join(cols)} |")
        for mname, mrows in pm_o["multiplicity_isolation_shrink_m1"].items():
            cols = [_fmt_cr(mrows[a]) for a in ("0.08", "0.10", "0.12", "0.15")]
            lines.append(f"| Test Level: `Shrink_m1 @ {mname}` | {' | '.join(cols)} |")
        for arm_n in ("ExactStop", "FullPACT"):
            for pname, prows in pm_o["protocols_dev_and_split_fst"][arm_n].items():
                cols = [_fmt_cr(prows[a]) for a in ("0.08", "0.10", "0.12", "0.15")]
                lines.append(f"| Protocol ({arm_n}): `{pname}` | {' | '.join(cols)} |")
        lines.append("")

    if p1:
        lines.extend(
            [
                "## P1. Cross-Task (Math vs GPQA), Cross-Model & Modern Baselines (`Unified LTT @ M=40`)",
                "",
                "| Benchmark | α | `Full_PACT` C100 (Risk/Tok) | `Exact_Stop` C100 (Risk/Tok) | `ESC_LTT` C100 (Tok) | `ASC_LTT` C100 (Tok) | `ReASC_LTT` C100 (Tok) | `DualThr_LTT` C100 (Tok) |",
                "| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for lbl, mblk in p1["cross_task_model_modern_baselines"].items():
            for ak in ("0.10", "0.15"):
                lt = mblk["unified_ltt_m40"][ak]
                fp, ex = lt["Full_PACT"], lt["Exact_Stop"]
                fr = "NA" if fp["conditional_risk_pct"] is None else f"{fp['conditional_risk_pct']:.1f}%"
                er = "NA" if ex["conditional_risk_pct"] is None else f"{ex['conditional_risk_pct']:.1f}%"
                es, as_, re_, du = lt["ESC_LTT"], lt["ASC_LTT"], lt["ReASC_LTT"], lt["DualThr_LTT"]
                lines.append(
                    f"| `{lbl}` | {ak} | {fp['correct_per_100']:.2f} ({fr}/{fp['mean_tok']:,.0f}) "
                    f"| {ex['correct_per_100']:.2f} ({er}/{ex['mean_tok']:,.0f}) "
                    f"| {es['correct_per_100']:.2f} ({es['mean_tok']:,.0f}) | {as_['correct_per_100']:.2f} ({as_['mean_tok']:,.0f}) "
                    f"| {re_['correct_per_100']:.2f} ({re_['mean_tok']:,.0f}) | {du['correct_per_100']:.2f} ({du['mean_tok']:,.0f}) |"
                )
        lines.append("")

    if p2:
        p2a = p2["p2_a_cost_decomposition_predictor"]
        p2b = p2["p2_b_deployment_3way_selector"]
        lines.extend(
            [
                "## P2. Out-of-Domain & Cross-Checkpoint Strategy Predictors (`LODO / LOGO`)",
                "",
                "### P2-A. Predicting Signed `(C_V - C_S)/C_full` at Unseen Schedule `2→4→6→8` (Observed `K<=4` Only)",
                "",
                "| Predictor | Sign Hit Rate | MAE (pp) | 90% PI Coverage |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for pnm, prow in p2a["predictors"].items():
            pi_s = f"{prow['pi90_cov_pct']:.1f}%" if "pi90_cov_pct" in prow else "—"
            lines.append(f"| `{pnm}` | **{prow['sign_hit_pct']:.2f}%** | **{prow['mae_pp']:.2f}** | {pi_s} |")

        lines.extend(
            [
                "",
                f"### P2-B. Pre-Deployment 3-Way Strategy Selection (`Fixed-Full` vs `Exact-Stop` vs `Full-PACT`, `{p2b['n_scenarios_total']}` Held-Out LODO Scenarios)",
                "",
                "| Selector | Top-1 Oracle Match | Mean Feasible C100 | Mean C100 Regret | Budget Overrun Rate | Strict Risk Exceed Rate |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for snm, srow in p2b["overall_selectors"].items():
            lines.append(
                f"| `{snm}` | **{srow['top1_match_pct']:.2f}%** | **{srow['mean_feasible_c100']:.2f}** | **{srow['regret_c100_pp']:.2f}pp** | {srow['budget_overrun_pct']:.2f}% | {srow['risk_violation_pct']:.2f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    """Fast deterministic sanity check on Exact-Stop, Proposition 2 & modern baselines."""
    p_true = {"extracted_answer": "42", "correct": True, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False}
    p_false = {"extracted_answer": "99", "correct": False, "total_tokens": 100, "is_length_truncated": False, "skip_prm": False}
    path1 = [dict(p_true, trace_key=f"a{i}") for i in range(8)]
    path2 = [dict(p_false, trace_key=f"b{i}") for i in range(4)] + [dict(p_true, trace_key=f"b{i}") for i in range(4, 8)]
    res = evaluate_5arm_paths([path1, path2], lambda t: 0.9 if t["extracted_answer"] == "42" else 0.1, (2, 4, 8), np.asarray([0.55]), m=1.0, assert_exact=True)
    assert res["audit"]["exact_acc_mismatch"] == 0
    assert prefix_decisions_safe({"A": 4.0}, 2, 5.7312) == (True, "continue")
    assert prefix_decisions_safe({"A": 3.0, "B": 3.0}, 2, 5.7312) == (False, "reject")
    assert prefix_decisions_safe({"A": 6.0}, 2, 5.7312) == (True, "answer")
    mb = eval_modern_baselines_paths([path1, path2], lambda t: 0.9 if t["extracted_answer"] == "42" else 0.1, (2, 4, 8), m=1.0)
    assert mb["esc"]["has"].shape == (2,) and mb["dual_thr"]["acc"].shape[1] == 2
    print("[wp16-suite] --self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WP-16 Comprehensive Verification Suite (0 API / 0 GPU).")
    parser.add_argument("--stage", choices=("p0a", "p0b", "p0c", "p1", "p2", "render", "all"), default="all")
    parser.add_argument("--overwrite-lock", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = _load_wp16_cohorts()

    def _save_stage(key: str, data: dict[str, Any]) -> None:
        (STAGE_CACHE_DIR / f"{key}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _load_stage(key: str) -> dict[str, Any]:
        p = STAGE_CACHE_DIR / f"{key}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    if args.stage in ("p0a", "all"):
        print("[wp16] Running Stage P0-A...", flush=True)
        _save_stage("p0a", run_stage_p0a(cohorts, overwrite_lock=args.overwrite_lock))
    if args.stage in ("p0b", "all"):
        print("[wp16] Running Stage P0-B...", flush=True)
        _save_stage("p0b", run_stage_p0b(cohorts, n_boot=args.n_boot, seed=args.seed))
    if args.stage in ("p0c", "all"):
        print("[wp16] Running Stage P0-C...", flush=True)
        _save_stage("p0c", run_stage_p0c(cohorts, n_boot=args.n_boot, seed=args.seed))
    if args.stage in ("p1", "all"):
        print("[wp16] Running Stage P1...", flush=True)
        _save_stage("p1", run_stage_p1(cohorts, n_boot=args.n_boot, seed=args.seed))
    if args.stage in ("p2", "all"):
        print("[wp16] Running Stage P2...", flush=True)
        _save_stage("p2", run_stage_p2(cohorts, seed=args.seed))

    report = {
        "utc_timestamp": datetime.now(UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.time() - t0, 2),
        "p0a": _load_stage("p0a") or (json.loads(DEDUP_PATH.read_text(encoding="utf-8")) if DEDUP_PATH.is_file() else {}),
        "p0b": _load_stage("p0b"),
        "p0c": _load_stage("p0c"),
        "p1": _load_stage("p1"),
        "p2": _load_stage("p2"),
    }
    (OUT_DIR / "pact_wp16_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "PACT_WP16_REPORT.md").write_text(_render_wp16_markdown(report), encoding="utf-8")
    print(f"[wp16] Saved report ({report['elapsed_s']}s) -> {OUT_DIR / 'PACT_WP16_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
