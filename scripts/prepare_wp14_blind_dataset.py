"""Step 1a of WP-14: Generate pre-registration lock BEFORE creating/collecting BlindHard-112."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.evaluation.trustworthy import TrustworthyItem
from ricl_experiment.pact import PactRoutingConfig, fit_platt_calibrator, route_prefix_causal
from scripts.run_pact_upgrade_suite import _load_all_datasets, _score_fn_from_map

OUT_ROOT = REPO_ROOT / "results" / "pact_wp14_blind"
DS_DIR = OUT_ROOT / "dataset"
CKPT_DIR = REPO_ROOT / "results" / "wodag_v2_checkpoints" / "lora_full310_ep1"

EXISTING_PROBLEM_FILES: tuple[Path, ...] = (
    Path(r"D:\project\RiCL_experiment\data\track3-hard310\problems.jsonl"),
    REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "fresh2025" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond" / "dataset" / "problems.jsonl",
)

SOURCE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("MathArena/aime_2026", "aime_2026", "aime2026"),
    ("MathArena/hmmt_nov_2025", "hmmt_nov_2025", "hmmt_nov_2025"),
    ("MathArena/cmimc_2025", "cmimc_2025", "cmimc2025"),
    ("MathArena/apex_2025", "apex_2025", "apex2025"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(txt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(txt or "").lower())


def _fit_hard201_global_platt() -> dict[str, float]:
    """Fit Global Platt strictly on Hard-201 PACT-1Pass (100 perms, seed=42)."""
    h201 = _load_all_datasets()["Hard-201"]
    pids = h201["pids"]
    fam_a, fam_b = h201["fam_a"], h201["fam_b"]
    sfn = _score_fn_from_map(h201["wmaps"]["p_adapt"])
    cfg = PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, support_variant="full_tpcs")

    items: list[TrustworthyItem] = []
    rng = random.Random(42)
    for _ in range(100):
        for pid in pids:
            a_tr, b_tr = list(fam_a[pid]), list(fam_b[pid])
            rng.shuffle(a_tr)
            rng.shuffle(b_tr)
            res = route_prefix_causal(a_tr[:4], b_tr[:4], sfn, cfg)
            items.append(TrustworthyItem(pid, res.question_group_id, "PACT_1Pass", res.has_answer, res.correct, res.confidence, res.total_tokens))

    scores = [float(x.confidence) if x.has_answer else 0.0 for x in items]
    labels = [1 if (x.has_answer and x.correct) else 0 for x in items]
    pl = fit_platt_calibrator(scores, labels)
    return {"slope": round(float(pl.slope), 8), "intercept": round(float(pl.intercept), 8)}


def _write_preregistration_lock() -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    weights_p = CKPT_DIR / "adapter_model.safetensors"
    cfg_p = CKPT_DIR / "adapter_config.json"
    if not weights_p.exists() or not cfg_p.exists():
        raise FileNotFoundError(f"Missing LoRA checkpoint files in {CKPT_DIR}")

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    platt_params = _fit_hard201_global_platt()

    lock = {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head_before_collection": git_head,
        "primary_method": "PACT-1Pass",
        "verifier": "p_adapt (Qwen2.5-Math-PRM-7B + lora_full310_ep1, single BF16 forward pass)",
        "lora_checkpoint_sha256": {
            "adapter_model.safetensors": _sha256_file(weights_p),
            "adapter_config.json": _sha256_file(cfg_p),
        },
        "routing_config": {
            "mode": "2to4to8",
            "tier1_tau": 0.50,
            "tier2_tau": 0.50,
            "tier2_min_votes": 3,
            "support_variant": "full_tpcs",
        },
        "secondary_cost_tau_preregistered": 0.30,
        "global_platt_hard201": platt_params,
        "modelswitch_external_weights_hard201": {"DS": 0.7861, "Q38": 0.7973},
        "preregistered_metrics": [
            "acc",
            "aurc",
            "eaurc",
            "risk_at_80",
            "ece_raw",
            "ece_global_platt",
            "fc_esr",
            "three_way_early_stop_decomposition",
            "cost_at_matched_risk_avg_tok_and_e2e_usd_and_e2e_lat",
        ],
        "comparison_baselines": [
            "PACT_Dual",
            "Fixed_K4_K8_p_adapt_Dual_RF",
            "B_NoGate_VerVote",
            "ModelSwitch_Weighted",
            "ModelSwitch_p_adapt_VoteOnly",
            "ModelSwitch_p_adapt_GateVote",
            "ReasonFlux_1.5B",
            "ReasonFlux_7B",
            "ESC",
            "ASC",
            "Ungated_SC",
        ],
    }
    lock_p = OUT_ROOT / "preregistration_lock.json"
    lock_p.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[wp14] Wrote preregistration lock -> {lock_p}", flush=True)
    return lock


def _fetch_hf_rows(dataset: str, split: str = "train") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config=default&split={split}&offset={offset}&length=100"
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = [x["row"] for x in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 100:
            break
        offset += len(batch)
    return rows


def _build_dedup_index() -> tuple[set[str], set[str], list[str]]:
    full_hashes: set[str] = set()
    pref80_hashes: set[str] = set()
    checked_files: list[str] = []
    for pf in EXISTING_PROBLEM_FILES:
        if not pf.exists():
            continue
        checked_files.append(str(pf))
        with pf.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                txt = row.get("problem") or row.get("question") or ""
                norm = _normalize_text(str(txt))
                if not norm:
                    continue
                full_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
                if len(norm) >= 80:
                    pref80_hashes.add(hashlib.sha256(norm[:80].encode("utf-8")).hexdigest())
    return full_hashes, pref80_hashes, checked_files


def _build_blind_dataset() -> dict[str, Any]:
    DS_DIR.mkdir(parents=True, exist_ok=True)
    full_idx, pref_idx, checked_files = _build_dedup_index()

    p_rows: list[dict[str, Any]] = []
    k_rows: list[dict[str, Any]] = []
    seen_new_hashes: set[str] = set()
    per_source: dict[str, int] = {}
    dropped_img = 0
    dropped_empty = 0
    dropped_overlap = 0

    for hf_name, src_tag, pid_prefix in SOURCE_SPECS:
        raw_rows = _fetch_hf_rows(hf_name, "train")
        kept = 0
        for idx, row in enumerate(raw_rows):
            prob_txt = str(row.get("problem") or "").strip()
            ans_txt = str(row.get("answer") if row.get("answer") is not None else "").strip()
            if not prob_txt or not ans_txt:
                dropped_empty += 1
                continue
            low = prob_txt.lower()
            if any(tok in low for tok in ("\\includegraphics", "http://", "https://", "<img")):
                dropped_img += 1
                continue

            norm = _normalize_text(prob_txt)
            h_full = hashlib.sha256(norm.encode("utf-8")).hexdigest()
            h_pref = hashlib.sha256(norm[:80].encode("utf-8")).hexdigest() if len(norm) >= 80 else ""
            if h_full in full_idx or (h_pref and h_pref in pref_idx) or h_full in seen_new_hashes:
                dropped_overlap += 1
                continue
            seen_new_hashes.add(h_full)

            raw_idx = str(row.get("problem_idx", idx))
            pid = f"{pid_prefix}__{raw_idx}"
            gid = f"{src_tag}:{raw_idx}"
            ptypes = row.get("problem_type")
            if isinstance(ptypes, list) and ptypes:
                diff = ",".join(str(x) for x in ptypes)
            elif row.get("source"):
                diff = str(row["source"])
            else:
                diff = src_tag

            p_rows.append(
                {
                    "problem_id": pid,
                    "question_group_id": gid,
                    "source": src_tag,
                    "difficulty_tag": diff,
                    "problem": prob_txt,
                }
            )
            k_rows.append({"problem_id": pid, "question_group_id": gid, "reference_answer": ans_txt})
            kept += 1
        per_source[hf_name] = kept
        print(f"[wp14] fetched {hf_name}: raw={len(raw_rows)}, kept={kept}", flush=True)

    if len(p_rows) < 95:
        raise RuntimeError(f"Too few clean non-overlapping problems: {len(p_rows)} < 95")

    p_path = DS_DIR / "problems.jsonl"
    k_path = DS_DIR / "answer_key.jsonl"
    p_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in p_rows) + "\n", encoding="utf-8")
    k_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in k_rows) + "\n", encoding="utf-8")

    manifest = {
        "dataset_name": f"BlindHard-{len(p_rows)}",
        "total_problems": len(p_rows),
        "per_source": per_source,
        "dropped_empty": dropped_empty,
        "dropped_image": dropped_img,
        "dropped_overlap": dropped_overlap,
        "dedup_checked_files": checked_files,
        "problems_sha256": _sha256_file(p_path),
        "answer_key_sha256": _sha256_file(k_path),
    }
    (DS_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[wp14] Dataset manifest: {json.dumps(manifest, ensure_ascii=False)}", flush=True)
    return manifest


def main() -> None:
    _write_preregistration_lock()
    _build_blind_dataset()


if __name__ == "__main__":
    main()
