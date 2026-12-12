"""Prepare strictly deduplicated BlindOmniCert-260 independent evaluation dataset (+140 new problems).

Reads local Omni-MATH snapshot (``D:/project/RiCL_experiment/data/snapshots/omni_math-test.json``),
deduplicates against ALL 8 existing datasets (original 7 + ``results/pact_p1_blind120/dataset/problems.jsonl``)
via SHA-256 full text, 80-char prefix, question_group_id, and character 5-gram Jaccard >= 0.85,
and samples 140 stratified new problems:
  - omni_45_50: difficulty in [4.5, 5.0) (80 problems)
  - omni_50_55: difficulty in [5.0, 5.5] (40 problems)
  - omni_60_65: difficulty in [6.0, 6.5] (20 problems)

Combines read-only with BlindOmniCert-120 into ``results/pact_b1_blind260/dataset/problems_260.jsonl``
without modifying ``results/pact_p1_blind120/``.
"""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_pact_p1_blind120 import (
    EXISTING_PROBLEM_FILES,
    LOCK_PATH,
    OMNI_SNAPSHOT,
    _char_5grams,
    _is_clean_candidate,
    _norm_text,
    _sha256_file,
)

P1_DS_DIR = REPO_ROOT / "results" / "pact_p1_blind120" / "dataset"
OUT_ROOT = REPO_ROOT / "results" / "pact_b1_blind260"
DS_DIR = OUT_ROOT / "dataset"

EXISTING_8_FILES: tuple[Path, ...] = EXISTING_PROBLEM_FILES + (P1_DS_DIR / "problems.jsonl",)


def _build_8file_dedup_index() -> dict[str, Any]:
    full_h: set[str] = set()
    pref_h: set[str] = set()
    existing_gids: set[str] = set()
    existing_grams: list[frozenset[str]] = []
    gram_posting: dict[str, list[int]] = collections.defaultdict(list)
    checked: list[dict[str, Any]] = []

    for pf in EXISTING_8_FILES:
        if not pf.exists():
            raise FileNotFoundError(f"Missing required dedup reference file: {pf}")
        cnt = 0
        with pf.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                cnt += 1
                row = json.loads(line)
                gid = str(row.get("question_group_id") or "").strip()
                if gid:
                    existing_gids.add(gid)
                n = _norm_text(str(row.get("problem") or row.get("question") or ""))
                if not n:
                    continue
                full_h.add(hashlib.sha256(n.encode("utf-8")).hexdigest())
                if len(n) >= 80:
                    pref_h.add(hashlib.sha256(n[:80].encode("utf-8")).hexdigest())
                gs = _char_5grams(n)
                idx = len(existing_grams)
                existing_grams.append(gs)
                for g in gs:
                    gram_posting[g].append(idx)
        checked.append({"path": str(pf), "n_rows": cnt})

    return {
        "full_h": full_h,
        "pref_h": pref_h,
        "gids": existing_gids,
        "grams": existing_grams,
        "posting": gram_posting,
        "checked": checked,
    }


def main() -> None:
    if not OMNI_SNAPSHOT.exists():
        raise FileNotFoundError(f"Missing Omni-MATH snapshot: {OMNI_SNAPSHOT}")
    if not LOCK_PATH.exists():
        raise FileNotFoundError(f"Missing P0 preregistration lock: {LOCK_PATH}")

    DS_DIR.mkdir(parents=True, exist_ok=True)
    idx_obj = _build_8file_dedup_index()
    snap = json.loads(OMNI_SNAPSHOT.read_text(encoding="utf-8"))
    recs = snap.get("records", [])

    strata: dict[str, list[dict[str, Any]]] = {
        "omni_45_50": [],
        "omni_50_55": [],
        "omni_60_65": [],
    }
    seen_hashes: set[str] = set()
    seen_gids: set[str] = set()
    rejected_dup = 0
    max_kept_jacc = 0.0

    for rec in recs:
        try:
            diff = float(rec.get("difficulty") or 0.0)
        except (TypeError, ValueError):
            continue
        if 4.5 <= diff < 5.0 - 1e-9:
            band = "omni_45_50"
        elif 5.0 <= diff <= 5.5 + 1e-9:
            band = "omni_50_55"
        elif 6.0 <= diff <= 6.5 + 1e-9:
            band = "omni_60_65"
        else:
            continue

        ok, hf, jacc = _is_clean_candidate(rec, idx_obj, seen_hashes, seen_gids)
        if not ok:
            if jacc >= 0.85:
                rejected_dup += 1
            continue
        seen_hashes.add(hf)
        gid = str(rec.get("question_group_id") or "").strip()
        if gid:
            seen_gids.add(gid)
        max_kept_jacc = max(max_kept_jacc, jacc)
        strata[band].append(
            {
                "problem": str(rec["problem"]).strip(),
                "answer": str(rec["answer"]).strip(),
                "difficulty": diff,
                "orig_source": str(rec.get("source") or "omni_math"),
                "orig_uid": str(rec.get("unique_id") or ""),
                "question_group_id": gid or f"omni:{hf[:16]}",
                "hash": hf,
            }
        )

    targets = (("omni_45_50", 80), ("omni_50_55", 40), ("omni_60_65", 20))
    rng = random.Random(202612111)
    new_p_rows: list[dict[str, Any]] = []
    new_k_rows: list[dict[str, Any]] = []
    new_per_source: dict[str, int] = {}
    pool_avail = {b: len(strata[b]) for b in strata}

    for band, need_n in targets:
        cands = strata[band]
        if len(cands) < need_n:
            raise RuntimeError(f"Insufficient clean candidates in {band}: {len(cands)} < {need_n}")
        rng.shuffle(cands)
        chosen = cands[:need_n]
        new_per_source[band] = len(chosen)
        for idx, it in enumerate(chosen):
            pid = f"b260_{band}__{idx:03d}"
            gid = it["question_group_id"]
            new_p_rows.append(
                {
                    "problem_id": pid,
                    "question_group_id": gid,
                    "source": band,
                    "difficulty_tag": f"{band}_d{it['difficulty']:.1f}",
                    "orig_source": it["orig_source"],
                    "orig_uid": it["orig_uid"],
                    "problem": it["problem"],
                }
            )
            new_k_rows.append({"problem_id": pid, "question_group_id": gid, "reference_answer": it["answer"]})

    orig_p_rows = [json.loads(l) for l in (P1_DS_DIR / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_k_rows = [json.loads(l) for l in (P1_DS_DIR / "answer_key.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    all_p_rows = orig_p_rows + new_p_rows
    all_k_rows = orig_k_rows + new_k_rows

    assert len(all_p_rows) == 260 and len(all_k_rows) == 260
    assert len({r["problem_id"] for r in all_p_rows}) == 260
    assert len({r["question_group_id"] for r in all_p_rows}) == 260
    norm_ws = lambda s: re.sub(r"\s+", "", str(s).lower())
    assert len({norm_ws(r["problem"]) for r in all_p_rows}) == 260
    assert len({norm_ws(r["problem"]) for r in orig_p_rows} & {norm_ws(r["problem"]) for r in new_p_rows}) == 0

    np_path = DS_DIR / "new140_problems.jsonl"
    nk_path = DS_DIR / "new140_answer_key.jsonl"
    ap_path = DS_DIR / "problems_260.jsonl"
    ak_path = DS_DIR / "answer_key_260.jsonl"
    np_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in new_p_rows) + "\n", encoding="utf-8")
    nk_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in new_k_rows) + "\n", encoding="utf-8")
    ap_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_p_rows) + "\n", encoding="utf-8")
    ak_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_k_rows) + "\n", encoding="utf-8")

    tot_per_source = dict(collections.Counter(str(r["source"]) for r in all_p_rows))
    manifest = {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_name": "BlindOmniCert-260",
        "original_blind120_count": len(orig_p_rows),
        "new_added_count": len(new_p_rows),
        "total_problems": len(all_p_rows),
        "new140_per_source": new_per_source,
        "total260_per_source": tot_per_source,
        "clean_candidates_available_per_band": pool_avail,
        "rejected_exact_or_near_dup_count": rejected_dup,
        "overlap_count_with_all_existing": 0,
        "max_5gram_jaccard_kept": round(max_kept_jacc, 4),
        "dedup_checked_files": idx_obj["checked"],
        "preregistration_lock_sha256": _sha256_file(LOCK_PATH),
        "new140_problems_sha256": _sha256_file(np_path),
        "problems260_sha256": _sha256_file(ap_path),
    }
    (DS_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
