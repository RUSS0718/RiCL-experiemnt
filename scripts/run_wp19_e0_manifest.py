"""WP19 E0: Freeze reproducible input manifest, commit snapshots, hashes, and protocol metadata.

Strictly offline (0 API / 0 GPU) and read-only on all frozen historical artifacts.
Outputs: ``results/pact_wp19/e0_manifest/wp19_e0_manifest.json``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.wp17_common import sha256_file
from scripts.wp18_core import WP18_OUT_ROOT

OUT_PATH = REPO_ROOT / "results" / "pact_wp19" / "e0_manifest" / "wp19_e0_manifest.json"


def _git_output(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def _pkg_version(pkg: str) -> str | None:
    try:
        mod = importlib.import_module(pkg)
        return str(getattr(mod, "__version__", "unknown"))
    except (ImportError, AttributeError):
        return None


def main() -> None:
    snapshot_specs = {
        "p0": "fdd6874",
        "layer2": "20e93c5",
        "layer3": "a549a44",
        "layer4": "5b23f49",
    }
    snapshots: dict[str, dict[str, Any]] = {}
    for stage, short_ref in snapshot_specs.items():
        full_hash = _git_output(["rev-parse", short_ref])
        subject = _git_output(["show", "-s", "--format=%s", full_hash])
        committed_iso = _git_output(["show", "-s", "--format=%cI", full_hash])
        snapshots[stage] = {
            "short_ref": short_ref,
            "commit_sha": full_hash,
            "subject": subject,
            "committed_iso": committed_iso,
        }

    frozen_paths: dict[str, Path] = {
        "pilot300_protocol_lock": WP18_OUT_ROOT / "pilot300" / "wp18_pilot300_protocol_lock.json",
        "pilot300_traces": WP18_OUT_ROOT / "pilot300" / "traces_k8.jsonl",
        "pilot300_stage2b_scores": WP18_OUT_ROOT / "pilot300" / "prm" / "pilot300_stage2b_scores.jsonl",
        "pilot300_stage0_scores": WP18_OUT_ROOT / "pilot300" / "prm" / "pilot300_stage0_scores.jsonl",
        "pilot300_reserve_1996": WP18_OUT_ROOT / "pilot300" / "dataset" / "pilot300_reserve_1996.jsonl",
        "stage2_datasets_manifest": REPO_ROOT / "results" / "pact_wp17" / "stage2_datasets" / "stage2_datasets_manifest.json",
        "pool_inventory_report": WP18_OUT_ROOT / "stage18_0_pool_inventory" / "pool_inventory_report.json",
        "p0_audit_billing": WP18_OUT_ROOT / "issue85_p0_audit" / "billing_ledger_audit.json",
        "p0_audit_grading_manifest": WP18_OUT_ROOT / "issue85_p0_audit" / "grading_version_manifest.json",
        "layer3_selection_log": WP18_OUT_ROOT / "issue85_p1_dev" / "selection_log.json",
        "layer3_baseline_registry": WP18_OUT_ROOT / "issue85_p1_dev" / "baseline_registry.json",
        "layer3_paired_frontier": WP18_OUT_ROOT / "issue85_p1_dev" / "paired_frontier.json",
        "layer4_g1_1_frontier": WP18_OUT_ROOT / "issue85_layer4_power" / "g1_1_orthogonal_frontier.json",
        "layer4_power_gate_10k": WP18_OUT_ROOT / "issue85_layer4_power" / "layer4_power_gate_10k.json",
    }

    input_hashes: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for key, p in frozen_paths.items():
        if not p.is_file():
            missing.append(str(p))
            continue
        input_hashes[key] = {
            "path": p.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
    if missing:
        raise FileNotFoundError(f"Missing required frozen inputs for E0 manifest: {missing}")

    layer3_sel = json.loads(frozen_paths["layer3_selection_log"].read_text(encoding="utf-8"))
    g1_1 = json.loads(frozen_paths["layer4_g1_1_frontier"].read_text(encoding="utf-8"))

    manifest = {
        "schema_version": "wp19_e0_manifest_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_head": _git_output(["rev-parse", "HEAD"]),
        "offline_only": True,
        "issue_refs": ["#85", "#87"],
        "snapshots": snapshots,
        "reused_p0_audits": {
            "strict_score_loader": "ricl_experiment.pact.integrity.load_raw_score_rows",
            "strict_trace_assembler": "ricl_experiment.pact.integrity.assemble_trace_paths",
            "automated_unit_tests_reused": 215,
            "skip_redundant_raw_devmath_reaudit": True,
            "p0_3_adjudication_status": "SIGNED_OFF_SINGLE_REVIEWER",
            "private_mapping_and_prompts_excluded_from_public_issue": True,
        },
        "read_only_directories": [
            "results/track2-frozen200/",
            "results/pact_wp18/pilot300/",
            "results/pact_wp17/",
        ],
        "frozen_inputs": input_hashes,
        "protocol_partition_separation": {
            "layer3_locked_baselines": {
                "locked_A": layer3_sel["locked_A_arm"],
                "lossless_cert_for_S": layer3_sel["lossless_runtime_certificate_for_S"]["arm_id"],
                "m80_selected_B": layer3_sel["b_selection_m80"]["selected_B"],
                "m80_selected_non_learned_B": layer3_sel["b_selection_m80"]["selected_non_learned_B"],
                "m320_selected_B": layer3_sel["b_selection_m320"]["selected_B"],
                "m320_selected_non_learned_B": layer3_sel["b_selection_m320"]["selected_non_learned_B"],
            },
            "g1_1_exploratory_candidates": {
                "candidate_stage": g1_1.get("candidate_stage", "G1.1_exploratory"),
                "candidates": [
                    k
                    for k in g1_1.get("p_adapt_20splits_m80", {})
                    if any(tag in k for tag in ("Odd8", "S_Odd8", "SC", "TruncOnly"))
                ],
                "note": "DevMath-711 exploratory frontier candidates remain strictly separated from locked baselines and blind confirmation.",
            },
        },
        "fixed_seeds_and_runtime": {
            "gid_split_seeds": list(range(20)),
            "oof_cv_seed": 2026,
            "power_mc_seed": 20261215,
            "bootstrap_crn_seed": 20261214,
            "env_thread_caps": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                "numpy": _pkg_version("numpy"),
                "scipy": _pkg_version("scipy"),
                "matplotlib": _pkg_version("matplotlib"),
                "pytest": _pkg_version("pytest"),
            },
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} B)")


if __name__ == "__main__":
    main()
