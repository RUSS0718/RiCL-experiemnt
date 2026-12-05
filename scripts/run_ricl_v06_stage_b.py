"""Runner for Stage B (2A Only): Budgeted controlled comparison B0-B5 with full token ledger and cross-verifier ablation."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.care_study.datasets import CareProblem, load_care_splits
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, normalize_care_answer
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.ricl_v06.clients import V06ModelClient
from ricl_experiment.ricl_v06.core import VERDICT_REFUTED, VERDICT_UNKNOWN, VERDICT_VERIFIED, summarize_initial_pool
from ricl_experiment.ricl_v06.metrics import compare_paired_v06, evaluate_v06_records
from ricl_experiment.ricl_v06.stage_b import run_stage_b_arm_problem

ROOT = Path(__file__).resolve().parents[1]
CONTRACT6_PIDS: tuple[str, ...] = (
    "beyondaime__039",
    "beyondaime__074",
    "beyondaime__081",
    "beyondaime__026",
    "omnimath__test_03929",
    "beyondaime__012",
)


def _load_postnorm_2a_slice(
    ds_dir: Path,
    split_mode: str,
) -> tuple[list[CareProblem], dict[str, list[dict[str, Any]]], dict[str, str]]:
    splits = load_care_splits()
    hard250 = list(splits["beyondaime100"]) + list(splits["omnimath150"])
    by_id = {p.problem_id: p for p in hard250}
    man = json.loads((ds_dir / "phase1_manifest.json").read_text(encoding="utf-8"))
    dev52_ids = set(man["problem_ids"])

    raw_map = _load_keyed_jsonl(ds_dir / "traces.jsonl", lambda r: (r["problem_id"], int(r["sample_idx"])))
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (pid, _), r in sorted(raw_map.items()):
        is_trunc = bool(r.get("is_length_truncated") or r.get("finish_reason") == "length")
        norm_a = None if is_trunc else normalize_care_answer(r.get("extracted_answer"))
        prob = by_id.get(pid)
        corr = bool(norm_a and prob and is_answer_correct(pid, norm_a, prob.reference_answer))
        pools[pid].append({**r, "extracted_answer": norm_a, "correct": corr, "is_length_truncated": is_trunc})

    probs: list[CareProblem] = []
    buckets: dict[str, str] = {}
    for p in hard250:
        pid = p.problem_id
        if split_mode == "contract6" and pid not in CONTRACT6_PIDS:
            continue
        trs = pools.get(pid, [])
        if len(trs) < 4:
            continue
        g = summarize_initial_pool(trs, k0=4, problem_id=pid, reference_answer=p.reference_answer)
        if g["regime"] != "2A":
            continue
        probs.append(p)
        if g["majority_correct"]:
            buckets[pid] = "2A-Control"
        else:
            has_right = any(
                (not (t.get("is_length_truncated") or t.get("finish_reason") == "length"))
                and is_answer_correct(pid, t.get("extracted_answer"), p.reference_answer)
                for t in trs[:4]
            )
            buckets[pid] = "2A-MinRight" if has_right else "2A-AllWrong"
    if split_mode == "contract6":
        order = {pid: idx for idx, pid in enumerate(CONTRACT6_PIDS)}
        probs.sort(key=lambda p: order[p.problem_id])
    return probs, pools, buckets


def _summarize_stage_b_arm(
    arm_name: str,
    recs: list[dict[str, Any]],
    buckets: dict[str, str],
    dev52_ids: set[str],
    pools: dict[str, list[dict[str, Any]]],
    *,
    b0_recs: list[dict[str, Any]] | None = None,
    gmap: dict[str, str] | None = None,
) -> dict[str, Any]:
    ov = evaluate_v06_records(recs, group_key_map=gmap, initial_pools=pools, k0=4)
    n = len(recs)
    ext_list = [int(r.get("extra_tokens") or 0) for r in recs]
    ledgers = [r.get("ledger") or {} for r in recs]
    verdict_counts = {
        v: sum(1 for r in recs if r.get("verdict") == v)
        for v in (VERDICT_VERIFIED, VERDICT_REFUTED, VERDICT_UNKNOWN)
    }
    has_true_cand = [r for r in recs if r.get("true_cids")]
    verified_true_rate = round(sum(1 for r in has_true_cand if r.get("verified_true")) / max(1, len(has_true_cand)), 4)
    total_wrong_cands = sum(len(r.get("wrong_cids") or []) for r in recs)
    refuted_wrong_cands = sum(int(r.get("refuted_wrong_cnt") or 0) for r in recs)
    refuted_true_cands = sum(int(r.get("refuted_true_cnt") or 0) for r in recs)
    refuted_total_cands = refuted_wrong_cands + refuted_true_cands

    sub_metrics: dict[str, Any] = {}
    for b_lbl in ("2A-MinRight", "2A-Control", "2A-AllWrong"):
        b_recs = [r for r in recs if buckets.get(r["problem_id"]) == b_lbl]
        if b_recs:
            bn = len(b_recs)
            sub_metrics[b_lbl] = {
                "n": bn,
                "init_acc": round(sum(1 for r in b_recs if r.get("initial_majority_correct")) / bn, 4),
                "acc": round(sum(1 for r in b_recs if r.get("final_correct")) / bn, 4),
                "w_to_r": sum(1 for r in b_recs if r.get("w_to_r")),
                "r_to_w": sum(1 for r in b_recs if r.get("r_to_w")),
                "mean_extra_tok": round(sum(int(r.get("extra_tokens") or 0) for r in b_recs) / bn, 1),
            }
    for split_lbl, cond_fn in (("dev52", lambda pid: pid in dev52_ids), ("unseen_2a", lambda pid: pid not in dev52_ids)):
        s_recs = [r for r in recs if cond_fn(r["problem_id"])]
        if s_recs:
            sn = len(s_recs)
            sub_metrics[split_lbl] = {
                "n": sn,
                "init_acc": round(sum(1 for r in s_recs if r.get("initial_majority_correct")) / sn, 4),
                "acc": round(sum(1 for r in s_recs if r.get("final_correct")) / sn, 4),
                "w_to_r": sum(1 for r in s_recs if r.get("w_to_r")),
                "r_to_w": sum(1 for r in s_recs if r.get("r_to_w")),
            }

    out: dict[str, Any] = {
        "arm": arm_name,
        "overall": ov,
        "verdict_distribution": verdict_counts,
        "true_candidate_recall": verified_true_rate,
        "wrong_cand_elim_precision": round(refuted_wrong_cands / refuted_total_cands, 4) if refuted_total_cands > 0 else None,
        "wrong_cand_elim_recall": round(refuted_wrong_cands / total_wrong_cands, 4) if total_wrong_cands > 0 else None,
        "refuted_wrong_total": refuted_wrong_cands,
        "refuted_true_false_alarm": refuted_true_cands,
        "extra_tok_med_p90_max": [
            int(statistics.median(ext_list)),
            sorted(ext_list)[int(0.9 * max(0, n - 1))],
            max(ext_list, default=0),
        ],
        "ledger_means": {
            key: round(sum(int(l.get(key) or 0) for l in ledgers) / max(1, n), 1)
            for key in (
                "extraction_tokens",
                "probe_prompt_tokens",
                "probe_reasoning_tokens",
                "probe_completion_tokens",
                "repair_tokens",
                "checker_tokens",
                "total_extra_tokens",
            )
        },
        "subgroups": sub_metrics,
    }
    if b0_recs is not None and arm_name != "B0":
        out["vs_B0"] = compare_paired_v06(recs, b0_recs, group_key_map=gmap)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="contract6", choices=("contract6", "all2a53"))
    parser.add_argument("--pids", default="", help="Optional comma-separated problem_id subset.")
    parser.add_argument("--tag", default="tier_contract6")
    parser.add_argument("--arms", default="B0,B1_capped,B2,B3,B4,B5")
    parser.add_argument("--probe-mode", default="fast")
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--b1-mode", default="algo")
    parser.add_argument("--b1-max-tokens", type=int, default=2048)
    parser.add_argument("--b2-mode", default=None)
    parser.add_argument("--b2-max-tokens", type=int, default=None)
    parser.add_argument("--blind-verifier", default="")
    parser.add_argument("--max-fix", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=6)
    args = parser.parse_args(argv)

    ds_dir = ROOT / "artifacts" / "ricl_v06" / "deepseek-v4_1-flash"
    man = json.loads((ds_dir / "phase1_manifest.json").read_text(encoding="utf-8"))
    dev52_ids = set(man["problem_ids"])
    probs, pools, buckets = _load_postnorm_2a_slice(ds_dir, args.split)
    if args.pids.strip():
        keep_pids = {x.strip() for x in args.pids.split(",") if x.strip()}
        probs = [p for p in probs if p.problem_id in keep_pids]
        buckets = {pid: b for pid, b in buckets.items() if pid in keep_pids}
    gmap = {p.problem_id: p.question_group_id for p in probs}

    client = V06ModelClient(model="deepseek-v4.1-flash")
    blind_client = V06ModelClient(model=args.blind_verifier) if args.blind_verifier else None
    stage_dir = ds_dir / "stage_b" / args.tag
    stage_dir.mkdir(parents=True, exist_ok=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_results: dict[str, list[dict[str, Any]]] = {}

    for arm in arms:
        out_path = stage_dir / f"{arm}.jsonl"
        existing = _load_keyed_jsonl(out_path, lambda r: (r["problem_id"],))
        todo = [p for p in probs if p.problem_id not in existing]
        arm_mode = args.probe_mode
        arm_max_tok = args.max_tokens
        if arm == "B1_capped":
            arm_mode = args.b1_mode
            arm_max_tok = args.b1_max_tokens
        elif arm in ("B2", "B2_summary"):
            arm_mode = args.b2_mode or args.probe_mode
            arm_max_tok = args.b2_max_tokens or args.max_tokens

        if todo:
            def _one(prob: CareProblem) -> dict[str, Any]:
                return run_stage_b_arm_problem(
                    arm,
                    prob,
                    pools[prob.problem_id],
                    client,
                    k0=4,
                    probe_mode=arm_mode,
                    max_tokens_override=arm_max_tok if arm != "B0" else None,
                    blind_client=blind_client if arm in ("B3", "B4", "B5") else None,
                    max_fix=args.max_fix,
                )

            with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
                futs = {ex.submit(_one, p): p for p in todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    existing[(rec["problem_id"],)] = rec
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"[{args.tag}/{arm}] {len(existing)}/{len(probs)} {rec['problem_id']:22s} "
                        f"({buckets[rec['problem_id']]:11s}) act={rec['action']:28s} "
                        f"init={int(rec['initial_majority_correct'])} final={int(rec['final_correct'])} "
                        f"w2r={int(rec['w_to_r'])} r2w={int(rec['r_to_w'])} ext={rec['extra_tokens']} "
                        f"v={rec['cand_verdicts']} err={rec['probe_error'][:35]}",
                        flush=True,
                    )
        arm_results[arm] = [existing[(p.problem_id,)] for p in probs]

    b0_recs = arm_results.get("B0")
    summaries: dict[str, Any] = {}
    for arm, recs in arm_results.items():
        s = _summarize_stage_b_arm(arm, recs, buckets, dev52_ids, pools, b0_recs=b0_recs, gmap=gmap)
        if "B1_capped" in arm_results and arm != "B1_capped":
            s["vs_B1_capped"] = compare_paired_v06(recs, arm_results["B1_capped"], group_key_map=gmap)
        if "B2" in arm_results and arm != "B2":
            s["vs_B2_TextCritic"] = compare_paired_v06(recs, arm_results["B2"], group_key_map=gmap)
        if "B2_summary" in arm_results and arm != "B2_summary":
            s["vs_B2_summary"] = compare_paired_v06(recs, arm_results["B2_summary"], group_key_map=gmap)
        summaries[arm] = s

    summary_path = stage_dir / "stage_b_summary.json"
    summary_path.write_text(json.dumps({"config": vars(args), "n_problems": len(probs), "bucket_counts": dict((k, sum(1 for v in buckets.values() if v == k)) for k in set(buckets.values())), "arms": summaries}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {summary_path}", flush=True)
    for arm, s in summaries.items():
        ov = s["overall"]
        print(
            f"  {arm:10s} | acc={ov['accuracy']:.4f} ({ov['correct_count']}/{ov['n']}) | W->R={ov['w_to_r_count']} R->W={ov['r_to_w_count']} | "
            f"exec={ov['probe_exec_ok_rate']} | mean_ext={ov['mean_extra_tokens']} | med_p90_max={s['extra_tok_med_p90_max']} | "
            f"true_rec={s['true_candidate_recall']} wrong_prec={s['wrong_cand_elim_precision']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
