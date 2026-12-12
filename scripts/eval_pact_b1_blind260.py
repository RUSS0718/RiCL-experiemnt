"""B1 Expanded Independent Blind Evaluation: BlindOmniCert-260 (120 + 140 new) & BlindOmniCert-140-New.

Reads ``BlindOmniCert-120`` read-only alongside ``BlindOmniCert-140-New``, asserts zero overlap
and zero missing valid scores, and evaluates locked ``CertPACT_Tri248_m1.0`` & ``CertRISCAdd_Tri248_m1.0``
against ``RISC_Add_Hull``, ``RISC_TPCS_Hull``, and ``VecCISC`` hulls (``n_perms=100, n_boot=2000, seed=42``).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from ricl_experiment.wodag_v2.evaluation import pre_canonicalize_records
from scripts.eval_pact_p1_blind120 import _load_p1_dataset, _summarize_pool_profile
from scripts.run_pact_p0_frontier import K_LEVELS
from scripts.run_pact_tierA_stress_suite import (
    _build_base_permutations,
    _build_primary_specs,
    _build_verifier_cache,
    _clip01,
    _evaluate_dataset_tierA,
)
from scripts.run_pact_upgrade_suite import _load_jsonl

P1_DS_DIR = REPO_ROOT / "results" / "pact_p1_blind120" / "dataset"
B1_DIR = REPO_ROOT / "results" / "pact_b1_blind260"
B1_ALPHAS: tuple[float, ...] = (0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35)
B1_ABL_ALPHAS: tuple[float, ...] = (0.15, 0.20, 0.25, 0.30)


def _load_new140_dataset() -> dict[str, Any]:
    meta_path = B1_DIR / "new140_meta.jsonl"
    s2b_path = B1_DIR / "scores" / "new140_stage2b_scores.jsonl"
    if not meta_path.exists() or not s2b_path.exists():
        raise FileNotFoundError(f"Missing new140 artifacts: {meta_path}, {s2b_path}")
    meta = _load_jsonl(meta_path)
    pre_canonicalize_records(meta)
    s2b = {str(d["trace_key"]): d for d in _load_jsonl(s2b_path)}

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
    assert len(pids) == 140, f"Expected 140 complete problems in new140, got {len(pids)}"
    for pid in pids:
        fam_a[pid].sort(key=lambda x: int(x["sample_idx"]))
        fam_b[pid].sort(key=lambda x: int(x["sample_idx"]))

    wmap: dict[str, float] = {}
    for r in meta:
        if r.get("skip_prm") or r.get("is_length_truncated"):
            continue
        tk = str(r["trace_key"])
        if tk not in s2b:
            raise KeyError(f"Missing L4 stage2b score for valid trace {tk}")
        wmap[tk] = _clip01(s2b[tk]["ep1_prob"])

    return {
        "kind": "independent",
        "pids": pids,
        "fam_a": fam_a,
        "fam_b": fam_b,
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": {"p_adapt": wmap},
    }


def _merge_blind260(orig120: dict[str, Any], new140: dict[str, Any]) -> dict[str, Any]:
    orig_probs = _load_jsonl(P1_DS_DIR / "problems.jsonl")
    new_probs = _load_jsonl(B1_DIR / "dataset" / "new140_problems.jsonl")
    norm_ws = lambda s: re.sub(r"\s+", "", str(s).lower())
    assert len({norm_ws(r["problem"]) for r in orig_probs} & {norm_ws(r["problem"]) for r in new_probs}) == 0

    pids: list[str] = []
    fam_a: dict[str, list[dict[str, Any]]] = {}
    fam_b: dict[str, list[dict[str, Any]]] = {}
    wmap: dict[str, float] = {}
    for src_ds in (orig120, new140):
        smap = src_ds["wmaps"]["p_adapt"]
        for pid in src_ds["pids"]:
            assert pid not in fam_a, f"Duplicate PID {pid}"
            pids.append(pid)
            fam_a[pid] = list(src_ds["fam_a"][pid])
            fam_b[pid] = list(src_ds["fam_b"][pid])
            for tr in fam_a[pid] + fam_b[pid]:
                tk = str(tr["trace_key"])
                if tk in smap:
                    wmap[tk] = smap[tk]

    assert len(pids) == 260
    assert len({str(fam_a[p][0]["question_group_id"]) for p in pids}) == 260
    return {
        "kind": "independent",
        "pids": sorted(pids),
        "fam_a": fam_a,
        "fam_b": fam_b,
        "fam_a_label": "DS",
        "fam_b_label": "Q38",
        "wmaps": {"p_adapt": wmap},
    }


def _fmt_d(dc: dict[str, Any]) -> str:
    sig = "**" if dc["p_value"] < 0.05 else ""
    return f"{sig}{dc['diff_B_minus_A']*100:+.2f}pp{sig} ([{dc['ci_low']*100:+.2f}, {dc['ci_high']*100:+.2f}], {dc['p_value_display']})"


def _eval_one_suite(ds_name: str, ds: dict[str, Any], *, n_perms: int, n_boot: int, seed: int) -> dict[str, Any]:
    bp = _build_base_permutations(ds, n_perms=n_perms, seed=seed)
    vc = _build_verifier_cache(bp, ds["wmaps"]["p_adapt"], include_veccisc=True)
    specs = _build_primary_specs()
    audit_pairs = (
        ("CertPACT_248_m1.0", "CertPACT_Tri248_m1.0"),
        ("CertPACT_248_m1.0", "CertPACT_Tri248Strict_m1.0"),
        ("CertPACT_248_m0.0", "CertPACT_Tri248_m0.0"),
        ("CertPACT_28_m1.0", "CertPACT_Tri28_m1.0"),
        ("CertPACT_2468_m1.0", "CertPACT_Tri2468_m1.0"),
        ("CertRISCAdd_248_m1.0", "CertRISCAdd_Tri248_m1.0"),
    )
    hull_fams = {
        "risc_add_hull": [f"RISC_Add_K{k}" for k in K_LEVELS],
        "risc_tpcs_hull": [f"RISC_TPCS_K{k}" for k in K_LEVELS],
        "veccisc_ft_hull": [f"VecCISC_First_TPCS_K{k}" for k in K_LEVELS],
        "veccisc_fa_hull": [f"VecCISC_First_Add_K{k}" for k in K_LEVELS],
        "veccisc_st_hull": [f"VecCISC_Short_TPCS_K{k}" for k in K_LEVELS],
        "veccisc_sa_hull": [f"VecCISC_Short_Add_K{k}" for k in K_LEVELS],
    }
    res = _evaluate_dataset_tierA(
        vc,
        specs,
        n_perms=n_perms,
        n_boot=n_boot,
        seed=seed,
        alphas=B1_ALPHAS,
        did_alphas=B1_ABL_ALPHAS,
        audit_pairs=audit_pairs,
        hull_families=hull_fams,
        compare_strats=[
            "CertPACT_Tri248_m1.0",
            "CertPACT_Tri248Strict_m1.0",
            "CertRISCAdd_Tri248_m1.0",
            "CertPACT_Tri28_m1.0",
            "CertPACT_Tri2468_m1.0",
        ],
    )
    profile = _summarize_pool_profile(ds, vc)
    return {"pool_profile": profile, "eval": res}


def _render_markdown(report: dict[str, Any]) -> str:
    b260 = report["BlindOmniCert-260"]
    b140 = report["BlindOmniCert-140-New"]
    ov = b260["pool_profile"]["overall"]
    lines: list[str] = [
        "# B1 独立扩池盲测报告：`BlindOmniCert-260`（`120 + 140` 全新零重叠）& `BlindOmniCert-140-New`",
        "",
        f"- **评测口径**：冻结协议 `CertPACT_Tri248_m1.0` & `CertRISCAdd_Tri248_m1.0`，`n_perms={report['n_perms']}`, `n_boot={report['n_boot']}`, `seed={report['seed']}`, 耗时 `{report['elapsed_s']}s`",
        f"- **拆分规模**：`BlindOmniCert-260` (`n={b260['eval']['n_problems']}`, `n_cal={b260['eval']['n_cal_groups']}`, `n_eval={b260['eval']['n_eval_groups']}`)；`BlindOmniCert-140-New` (`n={b140['eval']['n_problems']}`, `n_cal={b140['eval']['n_cal_groups']}`, `n_eval={b140['eval']['n_eval_groups']}`)",
        "",
        "## 0. `BlindOmniCert-260` 基础难度谱与缩放特征（K=2 / 4 / 6 / 8）",
        "",
        "| 分组 | 题数 | `K=2` Acc (Tok) | `K=4` Acc (Tok) | `K=6` Acc (Tok) | `K=8` Acc (Tok) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **Overall-260** | {ov['n_problems']} | {ov['acc_by_k']['K2']*100:.2f}% ({ov['avg_tok_by_k']['K2']:,.0f}) | {ov['acc_by_k']['K4']*100:.2f}% ({ov['avg_tok_by_k']['K4']:,.0f}) | {ov['acc_by_k']['K6']*100:.2f}% ({ov['avg_tok_by_k']['K6']:,.0f}) | {ov['acc_by_k']['K8']*100:.2f}% ({ov['avg_tok_by_k']['K8']:,.0f}) |",
    ]
    for bname, bstat in b260["pool_profile"]["by_band"].items():
        lines.append(
            f"| `{bname}` | {bstat['n_problems']} | {bstat['acc_by_k']['K2']*100:.2f}% ({bstat['avg_tok_by_k']['K2']:,.0f}) | {bstat['acc_by_k']['K4']*100:.2f}% ({bstat['avg_tok_by_k']['K4']:,.0f}) | {bstat['acc_by_k']['K6']*100:.2f}% ({bstat['avg_tok_by_k']['K6']:,.0f}) | {bstat['acc_by_k']['K8']*100:.2f}% ({bstat['avg_tok_by_k']['K8']:,.0f}) |"
        )

    for label, blk_root in (("1. `BlindOmniCert-260`（全量 260 题, n_cal=130）", b260), ("2. `BlindOmniCert-140-New`（纯新增 140 题, n_cal=70）", b140)):
        ev = blk_root["eval"]
        lines.extend(
            [
                "",
                f"## {label} 等风险 × 等成本前沿",
                "",
                "| α | `CertPACT_Tri248_m1.0` Cov (Risk/Ctrl/Tok) | `CertRISCAdd_Tri248_m1.0` Cov (Tok) | `CertPACT` vs `RISC_Add_Hull` | `CertPACT` vs `RISC_TPCS_Hull` | `CertPACT` vs `VecCISC_Short_Add` | `CertRISCAdd` vs `RISC_Add_Hull` | 2×2 DiD (p) |",
                "| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for ak_f in B1_ALPHAS:
            ak = f"{ak_f:.2f}"
            blk = ev["by_alpha"][ak]
            sp = blk["strategies"]["CertPACT_Tri248_m1.0"]
            sr = blk["strategies"]["CertRISCAdd_Tri248_m1.0"]
            ip = blk["iso_comparisons"]["CertPACT_Tri248_m1.0"]
            ir = blk["iso_comparisons"]["CertRISCAdd_Tri248_m1.0"]
            did_s = _fmt_d(blk["ablation_did_tests"]["tpcs_m1.0_did"]) if "tpcs_m1.0_did" in blk["ablation_did_tests"] else "—"
            lines.append(
                f"| {ak} | {sp['mean_coverage']*100:.1f}% ({sp['mean_emp_risk']*100:.1f}%/{sp['risk_control_rate']*100:.0f}%/{sp['avg_tok']:,.0f}) "
                f"| {sr['mean_coverage']*100:.1f}% ({sr['avg_tok']:,.0f}) "
                f"| {_fmt_d(ip['vs_risc_add_hull']['delta_coverage'])} "
                f"| {_fmt_d(ip['vs_risc_tpcs_hull']['delta_coverage'])} "
                f"| {_fmt_d(ip['vs_veccisc_sa_hull']['delta_coverage'])} "
                f"| {_fmt_d(ir['vs_risc_add_hull']['delta_coverage'])} "
                f"| {did_s} |"
            )

        lines.append("")
        for sname, pa in ev["pruning_exactness_audit"].items():
            lines.append(
                f"- Pruning Audit `{sname}`: rate=`{pa['mean_prune_rate']*100:.1f}%`, "
                f"ΔTok=`{pa['mean_delta_tok_vs_unpruned']:+,.0f}`, mismatch=`{pa['acc_mask_mismatch_count']}/{pa['corr_mask_mismatch_count']}` (**{pa['violation_rate']*100:.4f}%**)"
            )
    lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    import random

    rng = random.Random(99)
    fam_a, fam_b, wmap = {}, {}, {}
    for idx in range(260):
        pid = f"mock_{idx:03d}"
        band = "omni_45_50" if idx < 80 else ("omni_50_55" if idx < 160 else ("omni_60_65" if idx < 220 else "omni_70_75"))
        fam_a[pid], fam_b[pid] = [], []
        for s in range(4):
            for coh, dst in (("deepseek", fam_a[pid]), ("qwen3_8", fam_b[pid])):
                ans = "42" if rng.random() < 0.8 else str(rng.randint(1, 5))
                tk = f"{coh}|{pid}|{s}"
                wmap[tk] = 0.9 if ans == "42" else 0.2
                dst.append(
                    {
                        "problem_id": pid,
                        "question_group_id": f"grp_{pid}",
                        "source": band,
                        "sample_idx": s,
                        "trace_key": tk,
                        "extracted_answer": ans,
                        "is_length_truncated": False,
                        "skip_prm": False,
                        "correct": ans == "42",
                        "total_tokens": 5000,
                        "latency_s": 20.0,
                    }
                )
    mock_ds = {"kind": "independent", "pids": sorted(fam_a), "fam_a": fam_a, "fam_b": fam_b, "wmaps": {"p_adapt": wmap}}
    res = _eval_one_suite("Mock260", mock_ds, n_perms=2, n_boot=50, seed=42)
    assert res["eval"]["n_cal_groups"] == 130 and res["eval"]["pruning_exactness_audit"]["CertPACT_Tri248_m1.0"]["violation_rate"] == 0.0
    print("[b1-eval] --self-test PASSED (260-problem full pipeline verified).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B1 BlindOmniCert-260 and BlindOmniCert-140-New.")
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    t0 = time.time()
    B1_DIR.mkdir(parents=True, exist_ok=True)
    orig120 = _load_p1_dataset()
    new140 = _load_new140_dataset()
    full260 = _merge_blind260(orig120, new140)

    res260 = _eval_one_suite("BlindOmniCert-260", full260, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)
    res140 = _eval_one_suite("BlindOmniCert-140-New", new140, n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed)

    report = {
        "n_perms": args.n_perms,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 2),
        "BlindOmniCert-260": res260,
        "BlindOmniCert-140-New": res140,
    }
    (B1_DIR / "pact_b1_blind260_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (B1_DIR / "PACT_B1_BLIND260_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"[b1-eval] COMPLETE in {report['elapsed_s']}s -> {B1_DIR / 'PACT_B1_BLIND260_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
