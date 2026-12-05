"""Recompute available CARE baselines and audit frozen Phase 1 eligibility offline."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from ricl_experiment.care_study.care_metrics import _precanonicalize_pools, evaluate_calibration_mc
from ricl_experiment.care_study.historical_bridge import cohort_to_care_pools
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.motivation_v5.data_audit import load_all_cohorts
from ricl_experiment.motivation_v5.grading import is_answer_correct

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/ricl-v06-phase0"
CANARIES = ("beyondaime__011", "omnimath__test_03687")
TARGET = {"2A-Wrong": 15, "2B-Wrong": 15, "2C-Deadlock": 10, "Control": 20}


def read_rows(path):
    """Load an optional local experiment artifact."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.is_file() else []


def write_result(name, data):
    """Write a machine-readable rerun result in the isolated artifact directory."""
    path = OUT / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{path}", flush=True)


def classify(prefix):
    """Use recorded finish reasons and a strict wrong-majority 2A definition."""
    if any(not r.get("ok", True) or r.get("finish_reason") not in ("stop", "length") for r in prefix):
        return "Unusable"
    votes = Counter(r["canonical_answer"] for r in prefix if r.get("canonical_answer"))
    trunc = sum(r["finish_reason"] == "length" for r in prefix)
    if not votes:
        return "2C-Deadlock" if trunc == len(prefix) else "Other"
    top = votes.most_common()
    winner = top[0][0]
    if len(top) == 1 and not trunc:
        return "Clean"
    correct = {r.get("canonical_answer") for r in prefix if r["correct"]}
    if winner in correct:
        return "Control"
    if len(top) == 1:
        return "2B-Wrong"
    if not correct:
        return "2B-Wrong"  # 2A all-wrong, eligible for the all-fail escalation arm.
    return "2A-Wrong" if top[0][1] > top[1][1] else "Tied-Wrong"


def audit_prefixes(pools, locked_ids):
    """Report quota counts per fixed, chronological k0, with canary eligibility."""
    results = {}
    for k0 in (2, 3, 4):
        states = {
            pid: classify(routes[:k0]) for pid, routes in pools.items()
            if pid in locked_ids and len(routes) >= k0
        }
        results[str(k0)] = {
            "counts": dict(Counter(states.values())),
            "canaries": {pid: states.get(pid, "Missing prefix") for pid in CANARIES},
            "candidates": {label: sorted(pid for pid, state in states.items() if state == label) for label in TARGET},
        }
    return results


def audit_pool_files(refs, locked_ids):
    """Measure baselines only where the corresponding archived scores are present."""
    eligibility, baseline = {}, []
    care = ROOT / "artifacts/care_study"
    for scope in (care / "pools", care / "smoke/pools"):
        for folder in sorted(scope.iterdir()):
            runs = defaultdict(list)
            for row in read_rows(folder / "traces.jsonl"):
                pid = row["problem_id"]
                ref = refs.get(pid)
                correct = is_answer_correct(pid, row.get("extracted_answer"), ref) if ref else row["correct"]
                runs[pid].append({**row, "correct": correct, "grade_source": "regraded" if ref else "archived"})
            grouped = _precanonicalize_pools({pid: sorted(rows, key=lambda r: r["sample_idx"]) for pid, rows in runs.items()})
            label = f"{scope.parent.name}/{folder.name}"
            eligibility[label] = audit_prefixes(grouped, locked_ids)
            cisc = {(r["problem_id"], r["sample_idx"]): r["verbal_conf"] for r in read_rows(folder / "cisc_conf.jsonl") if r.get("verbal_conf") is not None}
            for k, minimum in ((4, 4), (8, 8)):
                for subset, ids in (("all", set(grouped)), ("Hard-250", locked_ids), ("BeyondAIME", {p for p in locked_ids if p.startswith("beyondaime__")})):
                    selected = {pid: rows for pid, rows in grouped.items() if pid in ids and sum(bool(r.get("ok")) for r in rows) >= minimum and all(r.get("ok") for r in rows)}
                    if not selected:
                        continue
                    methods = [("SC", selected, {}, {})]
                    c_rows = {pid: rows for pid, rows in selected.items() if all((pid, r["sample_idx"]) in cisc for r in rows if r.get("canonical_answer")) and any(r.get("canonical_answer") for r in rows)}
                    methods.append(("CISC", c_rows, {"cisc_map": cisc}, {}))
                    for file in sorted(folder.glob("risc_*.jsonl")):
                        weights = {(r["problem_id"], normalize_care_answer(r["canonical_answer"])): float(r["p_yes"]) for r in read_rows(file) if r.get("yes_count", 0) + r.get("no_count", 0) > 0}
                        r_rows = {pid: rows for pid, rows in selected.items() if all((pid, r["canonical_answer"]) in weights for r in rows if r.get("canonical_answer")) and any(r.get("canonical_answer") for r in rows)}
                        name = "Self-RISC" if file.stem == "risc_self" else "Cross-RISC"
                        methods.append((name, r_rows, {"risc_map": weights}, {"scores": file.name}))
                    for method, rows, kwargs, extra in methods:
                        if not rows:
                            continue
                        result = evaluate_calibration_mc(rows, method=method, k_sub=k, n_perms=50, **kwargs)
                        sc = evaluate_calibration_mc(rows, method="SC", k_sub=k, n_perms=50) if method != "SC" else result
                        baseline.append({"pool": label, "subset": subset, **extra, **result,
                                         "sc_aurc_same_subset": sc["naive_aurc"], "problem_ids": sorted(rows)})
    return eligibility, baseline


def main():
    """Keep historical model sources independent and retain all coverage gaps."""
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = ROOT / "data/track3-hard310/problems.jsonl"
    key = dataset.with_name("answer_key.jsonl")
    hard = {r["problem_id"] for r in read_rows(dataset) if r["problem_id"].startswith(("beyondaime__", "omnimath__"))}
    assert len(hard) == 250 and set(CANARIES) <= hard
    refs = {r["problem_id"]: r["reference_answer"] for r in read_rows(key)}
    cohorts = load_all_cohorts()
    sources = {}
    for label, problems in cohorts.items():
        grouped = cohort_to_care_pools(problems)
        for prob in problems:
            for trace, route in zip(grouped[prob.problem_id], prob.routes, strict=True):
                trace["finish_reason"] = route.call1_finish_reason
                trace["is_length_truncated"] = route.call1_finish_reason == "length"
        sources[label] = _precanonicalize_pools(grouped)
    eligibility = {label: audit_prefixes(rows, hard) for label, rows in sources.items()}
    extra_eligibility, baselines = audit_pool_files(refs, hard)
    eligibility.update(extra_eligibility)
    write_result("slice_audit.json", {
        "problem_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "answer_key_sha256": hashlib.sha256(key.read_bytes()).hexdigest(),
        "n_hard250": len(hard), "quota": TARGET, "sources": eligibility,
    })
    for label, grouped in sources.items():
        for name, subset in (("all", grouped), ("Hard-250", {pid: rows for pid, rows in grouped.items() if pid in hard})):
            if not subset:
                continue
            k = min(8, int(sorted(map(len, subset.values()))[len(subset) // 2]))
            baselines.append({"pool": label, "subset": name, "short_pools": sum(len(rows) < k for rows in subset.values()),
                              **evaluate_calibration_mc(subset, method="SC", k_sub=k, n_perms=50)})
    write_result("baseline_replay.json", baselines)


if __name__ == "__main__":
    main()
