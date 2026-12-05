"""CLI runner for RiCL-v0.6 Phase 0, Pool Collection, Phase 1 Go/No-Go Gate, and Phase 2 Hard-250."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ricl_experiment.care_study.datasets import CareProblem, load_care_splits
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, normalize_care_answer
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.ricl_v06 import V06Config, V06ModelClient, solve_problem_v06, summarize_initial_pool
from ricl_experiment.ricl_v06.baselines import (
    collect_v06_traces,
    evaluate_budget_matched_resample,
    evaluate_care_scale_baselines,
    evaluate_sc_from_pool,
    run_cisc_on_pool,
    run_risc_on_pool,
    run_tir_sc_baseline,
)
from ricl_experiment.ricl_v06.metrics import compare_paired_v06, evaluate_phase1_gates, evaluate_v06_records

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts" / "ricl_v06"
CANARIES: tuple[str, ...] = ("beyondaime__011", "omnimath__test_03687")


def _model_tag(model: str) -> str:
    return model.replace("/", "_").replace(".", "_")


def _load_hard250() -> list[CareProblem]:
    splits = load_care_splits()
    return list(splits["beyondaime100"]) + list(splits["omnimath150"])


def _load_smoke5(probs: list[CareProblem]) -> list[CareProblem]:
    by_id = {p.problem_id: p for p in probs}
    picks = [by_id["beyondaime__011"], by_id["omnimath__test_03687"]]
    for p in probs:
        if p.problem_id not in {x.problem_id for x in picks} and p.source == "omni_math":
            picks.append(p)
            if len(picks) >= 5:
                break
    return picks


def _load_pool_grouped(traces_path: Path) -> dict[str, list[dict[str, Any]]]:
    rows = _load_keyed_jsonl(traces_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for (pid, _), rec in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        grouped.setdefault(pid, []).append(rec)
    return grouped


def _run_v06_arm(
    *,
    arm_name: str,
    client: V06ModelClient,
    problems: list[CareProblem],
    pools: dict[str, list[dict[str, Any]]],
    out_path: Path,
    cfg: V06Config,
    max_workers: int,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_keyed_jsonl(out_path, lambda r: (r["problem_id"],))
    todo = [p for p in problems if p.problem_id not in existing and len(pools.get(p.problem_id, [])) >= cfg.k0]
    if todo:
        lock = threading.Lock()
        done = len(existing)
        total = done + len(todo)

        def _one(prob: CareProblem) -> dict[str, Any]:
            rec = solve_problem_v06(
                prob.problem_id,
                prob.problem,
                prob.reference_answer,
                pools[prob.problem_id],
                client,
                config=cfg,
            )
            rec["question_group_id"] = prob.question_group_id
            rec["condition"] = arm_name
            return rec

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_one, p): p for p in todo}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except AllKeysExhaustedError as exc:
                    print(f"[{arm_name}] halted on key exhaustion: {exc}", flush=True)
                    break
                existing[(rec["problem_id"],)] = rec
                with lock:
                    done += 1
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"[{arm_name}] {done}/{total} {rec['problem_id']} reg={rec['regime']} "
                        f"act={rec['action']} init={rec['initial_majority_correct']} "
                        f"final={rec['final_correct']} r2w={rec['r_to_w']} w2r={rec['w_to_r']} "
                        f"probe_tok={rec['probe_tokens']} tot={rec['total_tokens']}",
                        flush=True,
                    )
    return [existing[(p.problem_id,)] for p in problems if (p.problem_id,) in existing]


def cmd_collect(args: argparse.Namespace) -> None:
    hard250 = _load_hard250()
    if args.split == "smoke5":
        probs = _load_smoke5(hard250)
    elif args.split == "beyondaime100":
        probs = [p for p in hard250 if p.source == "beyondaime"]
    elif args.split == "omnimath150":
        probs = [p for p in hard250 if p.source != "beyondaime"]
    elif args.split == "manifest":
        man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        keep = set(man["problem_ids"])
        probs = [p for p in hard250 if p.problem_id in keep]
    else:
        probs = hard250

    client = V06ModelClient(model=args.model, base_url=args.base_url)
    traces_path = Path(args.out_dir) / _model_tag(args.model) / "traces.jsonl"
    grouped = collect_v06_traces(client, probs, traces_path, k=args.k, max_workers=args.max_workers)
    summary = Counter()
    for p in probs:
        trs = grouped.get(p.problem_id, [])
        if len(trs) >= min(args.k, args.k0):
            g = summarize_initial_pool(trs, k0=min(args.k, args.k0))
            summary[g["regime"]] += 1
    print(f"[collect] {args.model} split={args.split} probs={len(grouped)}/{len(probs)} regimes={dict(summary)}", flush=True)


def cmd_freeze_phase1(args: argparse.Namespace) -> None:
    hard250 = _load_hard250()
    by_id = {p.problem_id: p for p in hard250}
    mtag = _model_tag(args.model)
    traces_path = Path(args.out_dir) / mtag / "traces.jsonl"
    pools = _load_pool_grouped(traces_path)
    quota = {"2A-Wrong": 15, "2B-Wrong": 15, "2C-Deadlock": 10, "Control": 20}

    buckets: dict[str, list[str]] = {k: [] for k in quota}
    all_states: dict[str, dict[str, Any]] = {}
    for p in hard250:
        trs = pools.get(p.problem_id, [])
        if len(trs) < args.k0:
            continue
        g = summarize_initial_pool(trs, k0=args.k0, problem_id=p.problem_id, reference_answer=p.reference_answer)
        reg = g["regime"]
        maj_ok = g["majority_correct"]
        if reg == "clean":
            label = "Clean"
        elif maj_ok:
            label = "Control"
        elif reg == "2A":
            has_right = any(
                (not (t.get("is_length_truncated") or t.get("finish_reason") == "length"))
                and is_answer_correct(p.problem_id, normalize_care_answer(t.get("extracted_answer")), p.reference_answer)
                for t in trs[: args.k0]
            )
            label = "2A-Wrong" if has_right else "2B-Wrong"
        elif reg == "2B":
            label = "2B-Wrong"
        else:
            label = "2C-Deadlock"
        all_states[p.problem_id] = {"label": label, "regime": reg, **g}
        if label in buckets:
            buckets[label].append(p.problem_id)

    # Sort deterministically by sha256 hash while keeping canaries first
    def _rank(pid: str) -> tuple[int, str]:
        return (0 if pid in CANARIES else 1, hashlib.sha256(pid.encode("utf-8")).hexdigest())

    selected: dict[str, list[str]] = {}
    slice_map: dict[str, str] = {}
    for lbl, target_n in quota.items():
        cands = sorted(buckets[lbl], key=_rank)[:target_n]
        selected[lbl] = cands
        for pid in cands:
            slice_map[pid] = lbl

    # Ensure both canaries are included even if one fell outside selected quota
    canary_notes: dict[str, str] = {}
    for cid in CANARIES:
        st = all_states.get(cid, {}).get("label", "Missing")
        canary_notes[cid] = st
        if cid not in slice_map and cid in all_states:
            slice_map[cid] = st

    manifest = {
        "model": args.model,
        "k0": args.k0,
        "n_pool_problems": len(all_states),
        "available_counts": {k: len(v) for k, v in buckets.items()},
        "selected_counts": {k: len(v) for k, v in selected.items()},
        "canary_states": canary_notes,
        "slice_buckets": slice_map,
        "problem_ids": sorted(slice_map.keys(), key=_rank),
    }
    out_path = Path(args.out_dir) / mtag / "phase1_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "slice_buckets"}, indent=2, ensure_ascii=False), flush=True)


def cmd_run_smoke(args: argparse.Namespace) -> None:
    hard250 = _load_hard250()
    probs = _load_smoke5(hard250)
    mtag = _model_tag(args.model)
    mdir = Path(args.out_dir) / mtag
    base_dir = mdir / "smoke5"
    client = V06ModelClient(model=args.model, base_url=args.base_url)
    pools = collect_v06_traces(client, probs, mdir / "traces.jsonl", k=args.k0, max_workers=args.max_workers)
    recs = _run_v06_arm(
        arm_name="RiCL_v0.6",
        client=client,
        problems=probs,
        pools=pools,
        out_path=base_dir / "ricl_v06.jsonl",
        cfg=V06Config(k0=args.k0),
        max_workers=args.max_workers,
    )
    ev = evaluate_v06_records(recs, initial_pools=pools, k0=args.k0)
    (base_dir / "smoke_summary.json").write_text(json.dumps(ev, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(ev, indent=2, ensure_ascii=False), flush=True)


def cmd_run_phase1(args: argparse.Namespace) -> None:
    hard250 = _load_hard250()
    by_id = {p.problem_id: p for p in hard250}
    mtag = _model_tag(args.model)
    mdir = Path(args.out_dir) / mtag
    manifest = json.loads((mdir / "phase1_manifest.json").read_text(encoding="utf-8"))
    probs = [by_id[pid] for pid in manifest["problem_ids"] if pid in by_id]
    slice_buckets: dict[str, str] = manifest["slice_buckets"]

    client = V06ModelClient(model=args.model, base_url=args.base_url)
    cross_model = args.cross_verifier or ("glm-5.3-flash" if "deepseek" in args.model else "deepseek-v4.1-flash")
    cross_client = V06ModelClient(model=cross_model)

    # Collect up to K=8 initial traces on the 60-problem slice for equal-budget Resample & Cross-RISC
    pools = collect_v06_traces(client, probs, mdir / "traces.jsonl", k=max(args.k0, 6), max_workers=args.max_workers)

    p1_dir = mdir / "phase1"
    p1_dir.mkdir(parents=True, exist_ok=True)
    v06_recs = _run_v06_arm(
        arm_name="RiCL_v0.6",
        client=client,
        problems=probs,
        pools=pools,
        out_path=p1_dir / "ricl_v06.jsonl",
        cfg=V06Config(k0=args.k0),
        max_workers=args.max_workers,
    )
    tok_map = {str(r["problem_id"]): int(r["total_tokens"]) for r in v06_recs}
    resample_matched = evaluate_budget_matched_resample(probs, pools, tok_map, k0=args.k0, condition="Resample_Matched")
    resample_kplus2 = evaluate_sc_from_pool(probs, pools, k=args.k0 + 2, condition="Resample_Kplus2")
    cross_risc_recs = run_risc_on_pool(
        cross_client, probs, pools, p1_dir / f"risc_cross_{_model_tag(cross_model)}.jsonl",
        condition="Cross-RISC", k=args.k0, k_v=4, max_workers=args.max_workers,
    )
    sc_init_recs = evaluate_sc_from_pool(probs, pools, k=args.k0, condition=f"SC_K{args.k0}")

    gmap = {p.problem_id: p.question_group_id for p in probs}
    gates = evaluate_phase1_gates(
        v06_recs,
        slice_buckets,
        resample_records=resample_matched,
        cross_risc_records=cross_risc_recs,
    )
    summary = {
        "model": args.model,
        "cross_verifier": cross_model,
        "n_problems": len(probs),
        "gates": gates,
        "sc_init": evaluate_v06_records(sc_init_recs, group_key_map=gmap),
        "resample_matched": evaluate_v06_records(resample_matched, group_key_map=gmap),
        "resample_kplus2": evaluate_v06_records(resample_kplus2, group_key_map=gmap),
        "cross_risc": evaluate_v06_records(cross_risc_recs, group_key_map=gmap),
        "v06_vs_sc_init": compare_paired_v06(v06_recs, sc_init_recs, group_key_map=gmap),
        "v06_vs_resample_matched": compare_paired_v06(v06_recs, resample_matched, group_key_map=gmap),
        "v06_vs_resample_kplus2": compare_paired_v06(v06_recs, resample_kplus2, group_key_map=gmap),
        "v06_vs_cross_risc": compare_paired_v06(v06_recs, cross_risc_recs, group_key_map=gmap),
    }
    (p1_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def cmd_run_phase2(args: argparse.Namespace) -> None:
    hard250 = _load_hard250()
    mtag = _model_tag(args.model)
    mdir = Path(args.out_dir) / mtag
    p2_dir = mdir / "phase2"
    p2_dir.mkdir(parents=True, exist_ok=True)

    client = V06ModelClient(model=args.model, base_url=args.base_url)
    cross_model = args.cross_verifier or ("glm-5.3-flash" if "deepseek" in args.model else "deepseek-v4.1-flash")
    cross_client = V06ModelClient(model=cross_model)

    # Full K=8 pool for SC_K8, CISC, Self-RISC, Cross-RISC, Naive-EarlyStop, CARE-Scale-Fixed
    pools = collect_v06_traces(client, hard250, mdir / "traces.jsonl", k=8, max_workers=args.max_workers)
    gmap = {p.problem_id: p.question_group_id for p in hard250}

    arms_records: dict[str, list[dict[str, Any]]] = {
        f"SC_K{args.k0}": evaluate_sc_from_pool(hard250, pools, k=args.k0, condition=f"SC_K{args.k0}"),
        "SC_K8": evaluate_sc_from_pool(hard250, pools, k=8, condition="SC_K8"),
    }
    arms_records.update(evaluate_care_scale_baselines(hard250, pools, k0=2, k_max=8))
    arms_records["CISC"] = run_cisc_on_pool(client, hard250, pools, p2_dir / "cisc_conf.jsonl", k=8, max_workers=args.max_workers)
    arms_records["Self-RISC"] = run_risc_on_pool(
        client, hard250, pools, p2_dir / "risc_self.jsonl", condition="Self-RISC", k=8, max_workers=args.max_workers
    )
    arms_records["Cross-RISC"] = run_risc_on_pool(
        cross_client, hard250, pools, p2_dir / f"risc_cross_{_model_tag(cross_model)}.jsonl",
        condition="Cross-RISC", k=8, max_workers=args.max_workers,
    )
    if not args.skip_tir:
        arms_records["TIR-SC"] = run_tir_sc_baseline(
            client, hard250, p2_dir / "tir_sc.jsonl", k=args.k0, max_workers=args.max_workers
        )

    v06_variants = [
        ("RiCL_v0.6", V06Config(k0=args.k0), "ricl_v06.jsonl"),
        ("PROVE-style (w/o Gate)", V06Config(k0=args.k0, abl_no_gate=True), "abl_no_gate.jsonl"),
        ("w/o Fast Decoupled Probe", V06Config(k0=args.k0, abl_high_effort_probe=True), "abl_high_effort.jsonl"),
        ("w/o Blind Checker", V06Config(k0=args.k0, abl_no_blind_checker=True), "abl_no_blind.jsonl"),
        ("w/o 2A Escalation", V06Config(k0=args.k0, abl_no_2a_escalation=True), "abl_no_2a_esc.jsonl"),
        ("w/o 2C Escalation", V06Config(k0=args.k0, abl_no_2c_escalation=True), "abl_no_2c_esc.jsonl"),
    ]
    for name, cfg, fname in v06_variants:
        if args.main_only and name != "RiCL_v0.6":
            continue
        arms_records[name] = _run_v06_arm(
            arm_name=name,
            client=client,
            problems=hard250,
            pools=pools,
            out_path=p2_dir / fname,
            cfg=cfg,
            max_workers=args.max_workers,
        )

    metrics_by_arm = {
        name: evaluate_v06_records(recs, group_key_map=gmap, initial_pools=pools, k0=args.k0)
        for name, recs in arms_records.items()
    }
    paired_vs_v06 = {
        name: compare_paired_v06(arms_records["RiCL_v0.6"], recs, group_key_map=gmap)
        for name, recs in arms_records.items()
        if name != "RiCL_v0.6"
    }
    summary = {
        "model": args.model,
        "cross_verifier": cross_model,
        "n_problems": len(hard250),
        "metrics": metrics_by_arm,
        "paired_vs_ricl_v06": paired_vs_v06,
    }
    (p2_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--cross-verifier", default=None)
    parser.add_argument("--k0", type=int, default=4)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=8)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--split", default="hard250", choices=("smoke5", "beyondaime100", "omnimath150", "hard250", "manifest"))
    p_col.add_argument("--manifest", type=Path, default=None)

    sub.add_parser("freeze-phase1")
    sub.add_parser("run-smoke")
    sub.add_parser("run-phase1")
    p2 = sub.add_parser("run-phase2")
    p2.add_argument("--skip-tir", action="store_true")
    p2.add_argument("--main-only", action="store_true")

    args = parser.parse_args(argv)
    dispatch = {
        "collect": cmd_collect,
        "freeze-phase1": cmd_freeze_phase1,
        "run-smoke": cmd_run_smoke,
        "run-phase1": cmd_run_phase1,
        "run-phase2": cmd_run_phase2,
    }
    dispatch[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
