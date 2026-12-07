"""Offline Track 1 / T5 Pilot replay CLI for RiCL-woDAG v2."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from ricl_experiment.wodag_v2 import (
    HybridVerifier,
    HybridVerifierConfig,
    RoutingConfig,
    check_pilot_gate,
    evaluate_hetero_mc_replay,
    pre_canonicalize_records,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiCL-woDAG v2 Track 1/T5 offline pilot replay.")
    parser.add_argument("--meta", type=Path, required=True, help="Path to gate0a_meta.jsonl")
    parser.add_argument("--stage0", type=Path, required=True, help="Path to gate0a_scores.jsonl")
    parser.add_argument("--stage2a", type=Path, required=True, help="Path to stage2a_oof_scores.jsonl")
    parser.add_argument("--stage2b", type=Path, required=True, help="Path to stage2b_oof5_scores.jsonl")
    parser.add_argument("--verifier-mode", default="tri_zero_param", choices=["tri_zero_param", "dual_zero_param", "stage2a", "stage2b_ep1", "stage0_last"])
    parser.add_argument("--conf-rule", default="WinSum_over_K", choices=["WinSum_over_K", "CARE_x_WinMeanP", "CARE"])
    parser.add_argument("--tier1-tau", type=float, default=0.50)
    parser.add_argument("--tier2-tau", type=float, default=0.50)
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    args = parser.parse_args()

    meta = _load_jsonl(args.meta)
    pre_canonicalize_records(meta)
    s0 = {d["trace_key"]: d for d in _load_jsonl(args.stage0)}
    s2a = {d["trace_key"]: float(d["stage2a_oof_prob"]) for d in _load_jsonl(args.stage2a)}
    s2b = {d["trace_key"]: float(d["ep1_prob"]) for d in _load_jsonl(args.stage2b)}

    verifier = HybridVerifier(HybridVerifierConfig(mode=args.verifier_mode))
    score_map = verifier.score_map(stage0_scores=s0, stage2a_probs=s2a, stage2b_probs=s2b)
    cfg = RoutingConfig(mode="2to4to8", tier1_tau=args.tier1_tau, tier2_tau=args.tier2_tau, conf_rule=args.conf_rule)

    by_c_pid: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in meta:
        by_c_pid[str(r["cohort"])][str(r["problem_id"])].append(r)

    hard201_pids = sorted(set(by_c_pid["deepseek"]) & set(by_c_pid["qwen3_8"]))
    ds_glm_pids = sorted(set(by_c_pid["ds1017"]) & set(by_c_pid["glm5_3"]))

    def score_fn(trace: dict[str, Any]) -> float:
        return 0.0 if trace.get("skip_prm") else float(score_map.get(str(trace["trace_key"]), 0.0))

    hard201_res = evaluate_hetero_mc_replay(
        hard201_pids,
        by_c_pid["deepseek"],
        by_c_pid["qwen3_8"],
        score_fn,
        fam_a_label="DS",
        fam_b_label="Q38",
        config=cfg,
        n_perms=args.n_perms,
        n_boot=args.n_boot,
    )
    ds_glm_res = evaluate_hetero_mc_replay(
        ds_glm_pids,
        by_c_pid["ds1017"],
        by_c_pid["glm5_3"],
        score_fn,
        fam_a_label="DS1017",
        fam_b_label="GLM53",
        config=cfg,
        n_perms=args.n_perms,
        n_boot=args.n_boot,
    )
    gate = check_pilot_gate(hard201_res, strong_homo_key="Homo_Q38_K4_SC")

    report = {
        "config": {"verifier_mode": args.verifier_mode, "routing": cfg.__dict__},
        "hard201_ds_q38": hard201_res,
        "ds1017_glm53": ds_glm_res,
        "pilot_gate": gate,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"pilot_gate": gate, "hard201_methods": hard201_res["methods"], "ds_glm_methods": ds_glm_res["methods"]}, indent=2))


if __name__ == "__main__":
    main()
