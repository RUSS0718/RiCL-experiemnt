"""Runner for RiCL v0.7 pre-check: freeze blind summaries, run MS2 CEA audit, and compare GenSelect/EL-DGR/Math-SRC."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.care_study.datasets import CareProblem, load_care_splits
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl
from ricl_experiment.ricl_v06.clients import V06ModelClient
from ricl_experiment.ricl_v06.metrics import compare_paired_v06, evaluate_v06_records
from ricl_experiment.ricl_v06.v07_audit import (
    CandidatePack2A,
    build_2a_problem_pack,
    extract_frozen_blind_summary,
    run_cea_variant_problem,
    run_genselect_problem,
    run_math_src_problem,
    summarize_cea_sensitivity,
)

ROOT = Path(__file__).resolve().parents[1]

COHORT_CONFIGS: dict[str, dict[str, str]] = {
    "deepseek": {
        "traces_rel": "artifacts/ricl_v06/deepseek-v4_1-flash/traces.jsonl",
        "model": "deepseek-v4.1-flash",
        "out_rel": "artifacts/ricl_v07_precheck/deepseek-v4_1-flash",
    },
    "qwen3_8": {
        "traces_rel": "artifacts/ricl_v06/qwen3_8-flash/traces.jsonl",
        "model": "qwen3.8-flash",
        "out_rel": "artifacts/ricl_v07_precheck/qwen3_8-flash",
    },
    "glm5_3": {
        "traces_rel": "artifacts/care_study/pools/glm-5_3-flash/traces.jsonl",
        "model": "glm-5.3-flash",
        "out_rel": "artifacts/ricl_v07_precheck/glm-5_3-flash",
    },
}

CEA_VARIANTS: tuple[str, ...] = (
    "CEA_Base",
    "CEA_OrderSwap",
    "CEA_Vote_Real",
    "CEA_Vote_MajBoost",
    "CEA_Vote_AltBoost",
    "CEA_EvidenceMask",
    "CEA_PlaceboMask",
)


def load_2a_packs(traces_path: Path, *, k0: int = 4) -> list[CandidatePack2A]:
    """Load all post-normalization 2A problems from a cached CoT `traces.jsonl`."""
    splits = load_care_splits()
    prob_by_id: dict[str, CareProblem] = {}
    for plist in splits.values():
        for p in plist:
            prob_by_id[p.problem_id] = p

    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with traces_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                by_pid[rec["problem_id"]].append(rec)

    packs: list[CandidatePack2A] = []
    for pid in sorted(by_pid):
        prob = prob_by_id.get(pid)
        if not prob:
            continue
        pack = build_2a_problem_pack(prob, by_pid[pid], k0=k0)
        if pack is not None:
            packs.append(pack)
    return packs


def select_pack_subset(packs: list[CandidatePack2A], subset: str, pids_csv: str = "") -> list[CandidatePack2A]:
    """Select `all2a`, balanced `cea_focus` (all MinRight + matched Control), or `smoke6`."""
    if pids_csv.strip():
        keep = {x.strip() for x in pids_csv.split(",") if x.strip()}
        return [p for p in packs if p.problem.problem_id in keep]
    if subset == "all2a":
        return list(packs)

    minright = [p for p in packs if p.is_minright]
    ctrl_strict = [p for p in packs if p.maj_correct and p.vote_bucket in ("3_1", "2_1_x")]
    ctrl_tie = [p for p in packs if p.maj_correct and p.vote_bucket == "exact_tie"]
    ctrl = ctrl_strict + ctrl_tie

    if subset == "smoke6":
        mr_31 = [p for p in minright if p.vote_bucket == "3_1"][:2]
        mr_21 = [p for p in minright if p.vote_bucket == "2_1_x"][:1]
        mr_tie = [p for p in minright if p.vote_bucket == "exact_tie"][:1]
        picked = mr_31 + mr_21 + mr_tie
        rem = [p for p in (minright + ctrl) if p not in picked]
        return (picked + rem)[:6]

    if subset == "cea_focus":
        # Include ALL 2A-MinRight + equal count of Control (prioritizing strict majority 3:1 / 2:1:1 controls).
        n_ctrl = max(len(minright), min(len(ctrl), 15))
        return minright + ctrl[:n_ctrl]

    raise ValueError(f"Unknown subset: {subset}")


def _summarize_arm(recs: list[dict[str, Any]], *, gmap: dict[str, str], dev52_ids: set[str], baseline_recs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    ov = evaluate_v06_records(recs, group_key_map=gmap)
    n = len(recs)
    ext_toks = [int(r.get("extra_tokens") or 0) for r in recs]
    parse_rate = round(sum(1 for r in recs if r.get("parse_ok")) / max(1, n), 4)
    flip_rate = round(sum(1 for r in recs if r.get("flipped_from_maj")) / max(1, n), 4)

    sub: dict[str, Any] = {}
    for label, cond in (
        ("2A-MinRight", lambda r: bool(r.get("is_minright"))),
        ("2A-Control", lambda r: bool(r.get("initial_majority_correct"))),
        ("2A-AllWrong", lambda r: (not r.get("initial_majority_correct")) and (not r.get("is_minright"))),
        ("unseen_from_dev52", lambda r: r["problem_id"] not in dev52_ids),
        ("strict_maj_3_1", lambda r: r.get("vote_bucket") == "3_1"),
        ("strict_maj_2_1_x", lambda r: r.get("vote_bucket") == "2_1_x"),
        ("exact_tie", lambda r: r.get("vote_bucket") == "exact_tie"),
    ):
        sr = [r for r in recs if cond(r)]
        if sr:
            sn = len(sr)
            sub[label] = {
                "n": sn,
                "init_acc": round(sum(1 for r in sr if r.get("initial_majority_correct")) / sn, 4),
                "acc": round(sum(1 for r in sr if r.get("final_correct")) / sn, 4),
                "flipped": sum(1 for r in sr if r.get("flipped_from_maj")),
                "w_to_r": sum(1 for r in sr if r.get("w_to_r")),
                "r_to_w": sum(1 for r in sr if r.get("r_to_w")),
            }

    out = {
        "n": n,
        "init_accuracy": ov["init_accuracy"],
        "accuracy": ov["accuracy"],
        "net_gain_pp": ov["net_gain_pp"],
        "w_to_r": ov["w_to_r_count"],
        "r_to_w": ov["r_to_w_count"],
        "flip_rate": flip_rate,
        "parse_ok_rate": parse_rate,
        "mean_extra_tokens": ov["mean_extra_tokens"],
        "median_extra_tokens": sorted(ext_toks)[len(ext_toks) // 2] if ext_toks else 0,
        "subgroups": sub,
    }
    if baseline_recs:
        out["vs_MajK0"] = compare_paired_v06(recs, baseline_recs, group_key_map=gmap)
    return out


def _maj_baseline_records(packs: list[CandidatePack2A]) -> list[dict[str, Any]]:
    return [
        {
            "problem_id": p.problem.problem_id,
            "question_group_id": p.problem.question_group_id,
            "condition": "Maj_K0",
            "regime": "2A",
            "vote_bucket": p.vote_bucket,
            "is_minright": p.is_minright,
            "initial_majority_answer": p.maj_ans,
            "initial_majority_correct": p.maj_correct,
            "final_answer": p.maj_ans,
            "final_correct": p.maj_correct,
            "w_to_r": False,
            "r_to_w": False,
            "flipped_from_maj": False,
            "parse_ok": True,
            "init_tokens": p.init_tokens,
            "extra_tokens": 0,
            "total_tokens": p.init_tokens,
            "final_confidence": 0.5,
        }
        for p in packs
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", default="deepseek", choices=tuple(COHORT_CONFIGS))
    parser.add_argument("--tag", default="smoke6")
    parser.add_argument("--subset", default="smoke6", choices=("smoke6", "cea_focus", "all2a"))
    parser.add_argument("--cea-subset", default="cea_focus", choices=("smoke6", "cea_focus", "all2a"))
    parser.add_argument("--pids", default="")
    parser.add_argument("--stage", default="all", choices=("freeze", "cea", "baselines", "all"))
    parser.add_argument("--arms", default="CEA_Base,GenSelect_fast,GenSelect_algo,Math_SRC")
    parser.add_argument("--cea-variants", default=",".join(CEA_VARIANTS))
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args(argv)

    ccfg = COHORT_CONFIGS[args.cohort]
    out_dir = ROOT / ccfg["out_rel"] / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    all_packs = load_2a_packs(ROOT / ccfg["traces_rel"], k0=4)
    target_packs = select_pack_subset(all_packs, args.subset, args.pids)
    cea_packs = select_pack_subset(all_packs, args.cea_subset, args.pids) if not args.pids else target_packs
    pack_by_pid = {p.problem.problem_id: p for p in all_packs}

    dev52_man = ROOT / "artifacts/ricl_v06/deepseek-v4_1-flash/phase1_manifest.json"
    dev52_ids = set(json.loads(dev52_man.read_text(encoding="utf-8"))["problem_ids"]) if dev52_man.exists() else set()
    gmap = {p.problem.problem_id: p.problem.question_group_id for p in all_packs}

    client = V06ModelClient(model=ccfg["model"])

    # Phase 1: Freeze vote-blind structured summaries (reused by CEA_* and Math_SRC across all arms)
    needed_freeze = sorted(
        {p.problem.problem_id for p in target_packs} | {p.problem.problem_id for p in cea_packs}
    )
    freeze_path = out_dir.parent / "frozen_blind_summaries.jsonl"
    frozen_map = {k[0]: v for k, v in _load_keyed_jsonl(freeze_path, lambda r: (r["problem_id"],)).items()}
    todo_freeze = [pack_by_pid[pid] for pid in needed_freeze if pid not in frozen_map]
    if todo_freeze and args.stage in ("freeze", "cea", "baselines", "all"):
        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(extract_frozen_blind_summary, p, client): p for p in todo_freeze}
            for fut in as_completed(futs):
                rec = fut.result()
                frozen_map[rec["problem_id"]] = rec
                with freeze_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(
                    f"[{args.cohort}/freeze] {len(frozen_map)}/{len(all_packs)} {rec['problem_id']:22s} "
                    f"parse_ok={rec['parse_ok']} tok={rec['extract_tokens']}",
                    flush=True,
                )

    if args.stage == "freeze":
        return 0

    results_by_arm: dict[str, list[dict[str, Any]]] = {}

    def _run_cached(arm_name: str, sub_packs: list[CandidatePack2A], fn: Any, *, allow_api: bool = True) -> list[dict[str, Any]]:
        apath = out_dir / f"{arm_name}.jsonl"
        existing = {k[0]: v for k, v in _load_keyed_jsonl(apath, lambda r: (r["problem_id"],)).items()}
        todo = [p for p in sub_packs if p.problem.problem_id not in existing]
        if todo and allow_api:
            with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
                futs = {ex.submit(fn, p): p for p in todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    existing[rec["problem_id"]] = rec
                    with apath.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"[{args.cohort}/{args.tag}/{arm_name}] {len(existing)}/{len(sub_packs)} {rec['problem_id']:22s} "
                        f"bkt={rec['vote_bucket']:9s} mr={int(rec['is_minright'])} init={int(rec['initial_majority_correct'])} "
                        f"final={int(rec['final_correct'])} flip={int(rec['flipped_from_maj'])} "
                        f"parse={int(rec['parse_ok'])} tok={rec['extra_tokens']}",
                        flush=True,
                    )
        return [existing[p.problem.problem_id] for p in sub_packs if p.problem.problem_id in existing]

    # Phase 2: Baselines (`CEA_Base`, `GenSelect_fast`, `GenSelect_algo`, `Math_SRC`)
    if args.stage in ("baselines", "all"):
        baseline_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for barm in baseline_arms:
            if barm == "CEA_Base":
                results_by_arm[barm] = _run_cached(
                    "CEA_Base",
                    target_packs,
                    lambda p: run_cea_variant_problem("CEA_Base", p, frozen_map[p.problem.problem_id], client),
                )
            elif barm == "GenSelect_fast":
                results_by_arm[barm] = _run_cached(
                    "GenSelect_fast",
                    target_packs,
                    lambda p: run_genselect_problem(p, client, mode="fast", max_tokens_override=4096),
                )
            elif barm == "GenSelect_algo":
                algo_cap = 8192 if args.cohort == "deepseek" else 4096
                results_by_arm[barm] = _run_cached(
                    "GenSelect_algo",
                    target_packs,
                    lambda p, cap=algo_cap: run_genselect_problem(p, client, mode="algo", max_tokens_override=cap),
                )
            elif barm == "Math_SRC":
                results_by_arm[barm] = _run_cached(
                    "Math_SRC",
                    target_packs,
                    lambda p: run_math_src_problem(p, frozen_map[p.problem.problem_id], client),
                )

        # Derive zero-API EL-DGR view from `CEA_Base` verdicts
        if "CEA_Base" in results_by_arm:
            eldgr_recs = [
                {
                    **r,
                    "condition": "EL_DGR_Blind",
                    "final_answer": r["eldgr_answer"],
                    "final_correct": r["eldgr_correct"],
                    "w_to_r": r["eldgr_w_to_r"],
                    "r_to_w": r["eldgr_r_to_w"],
                    "flipped_from_maj": bool(r["eldgr_cid"] != r["maj_cid"]),
                }
                for r in results_by_arm["CEA_Base"]
            ]
            results_by_arm["EL_DGR_Blind"] = eldgr_recs

    # Phase 3: MS2 Counterfactual CEA Audit
    if args.stage in ("cea", "all"):
        for cvar in [v.strip() for v in args.cea_variants.split(",") if v.strip()]:
            if cvar in results_by_arm and len(results_by_arm[cvar]) >= len(cea_packs):
                continue
            results_by_arm[cvar] = _run_cached(
                cvar,
                cea_packs,
                lambda p, cv=cvar: run_cea_variant_problem(cv, p, frozen_map[p.problem.problem_id], client),
            )

    # Summarize everything cleanly
    maj_full = _maj_baseline_records(target_packs)
    arm_summaries: dict[str, Any] = {
        "Maj_K0": _summarize_arm(maj_full, gmap=gmap, dev52_ids=dev52_ids),
    }
    for aname, recs in results_by_arm.items():
        if not recs:
            continue
        ref_maj = _maj_baseline_records([pack_by_pid[r["problem_id"]] for r in recs])
        arm_summaries[aname] = _summarize_arm(recs, gmap=gmap, dev52_ids=dev52_ids, baseline_recs=ref_maj)

    cea_comparisons: dict[str, Any] = {}
    if "CEA_Base" in results_by_arm:
        base_r = results_by_arm["CEA_Base"]
        for cvar in ("CEA_OrderSwap", "CEA_Vote_Real", "CEA_Vote_MajBoost", "CEA_Vote_AltBoost", "CEA_EvidenceMask", "CEA_PlaceboMask"):
            if cvar in results_by_arm:
                cea_comparisons[f"{cvar}_vs_Base"] = summarize_cea_sensitivity(base_r, results_by_arm[cvar], name=f"{cvar} vs Base")
    if "CEA_Vote_MajBoost" in results_by_arm and "CEA_Vote_AltBoost" in results_by_arm:
        cea_comparisons["Vote_AltBoost_vs_MajBoost"] = summarize_cea_sensitivity(
            results_by_arm["CEA_Vote_MajBoost"], results_by_arm["CEA_Vote_AltBoost"], name="Vote_AltBoost vs Vote_MajBoost"
        )
    if "CEA_EvidenceMask" in results_by_arm and "CEA_PlaceboMask" in results_by_arm:
        cea_comparisons["PlaceboMask_vs_EvidenceMask"] = summarize_cea_sensitivity(
            results_by_arm["CEA_EvidenceMask"], results_by_arm["CEA_PlaceboMask"], name="PlaceboMask vs EvidenceMask"
        )

    paired_baselines: dict[str, Any] = {}
    if "CEA_Base" in results_by_arm:
        for other in ("GenSelect_fast", "GenSelect_algo", "Math_SRC", "EL_DGR_Blind"):
            if other in results_by_arm:
                paired_baselines[f"CEA_Base_vs_{other}"] = compare_paired_v06(
                    results_by_arm["CEA_Base"], results_by_arm[other], group_key_map=gmap
                )

    summary = {
        "cohort": args.cohort,
        "model": ccfg["model"],
        "tag": args.tag,
        "n_all_2a": len(all_packs),
        "n_target": len(target_packs),
        "n_cea": len(cea_packs),
        "frozen_total": len(frozen_map),
        "frozen_parse_ok_rate": round(
            sum(1 for r in frozen_map.values() if r.get("parse_ok")) / max(1, len(frozen_map)), 4
        ),
        "arms": arm_summaries,
        "cea_sensitivity": cea_comparisons,
        "paired_baselines": paired_baselines,
    }
    sum_path = out_dir / "v07_precheck_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
