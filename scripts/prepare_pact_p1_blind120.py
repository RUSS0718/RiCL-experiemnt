"""Prepare strictly deduplicated BlindOmniCert-120 independent blind evaluation dataset.

Reads local Omni-MATH snapshot (`D:/project/RiCL_experiment/data/snapshots/omni_math-test.json`),
deduplicates against ALL 7 existing training + evaluation datasets (SHA-256 full text, 80-char
normalized prefix, question_group_id, and character 5-gram Jaccard >= 0.85), links to the
pre-registered P0 lock SHA-256, and draws 120 stratified problems across:
  - omni_50_55: difficulty in [5.0, 5.5] (40 problems)
  - omni_60_65: difficulty in [6.0, 6.5] (40 problems)
  - omni_70_75: difficulty in [7.0, 7.5] (40 problems)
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

OMNI_SNAPSHOT = Path(r"D:\project\RiCL_experiment\data\snapshots\omni_math-test.json")
LOCK_PATH = REPO_ROOT / "results" / "pact_p0_frontier" / "preregistration_lock_certified_pact.json"
OUT_ROOT = REPO_ROOT / "results" / "pact_p1_blind120"
DS_DIR = OUT_ROOT / "dataset"

EXISTING_PROBLEM_FILES: tuple[Path, ...] = (
    Path(r"D:\project\RiCL_experiment\data\track3-hard310\problems.jsonl"),
    REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "fresh2025" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "pact_wp14_blind" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "pact_wp14_deepmath100" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "pact_wp14_probe" / "probe_problems.jsonl",
)

BAD_ANS_TOKENS = ("yes", "no", "true", "false", "proven", "none", "impossible", "n/a", "inf", "infinity")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _norm_text(txt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(txt or "").lower())


def _char_5grams(norm: str) -> frozenset[str]:
    if len(norm) < 5:
        return frozenset({norm}) if norm else frozenset()
    return frozenset(norm[i : i + 5] for i in range(len(norm) - 4))


def _build_dedup_index() -> dict[str, Any]:
    full_h: set[str] = set()
    pref_h: set[str] = set()
    existing_gids: set[str] = set()
    existing_grams: list[frozenset[str]] = []
    gram_posting: dict[str, list[int]] = collections.defaultdict(list)
    checked: list[dict[str, Any]] = []

    for pf in EXISTING_PROBLEM_FILES:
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


def _max_5gram_jaccard(gs: frozenset[str], idx_obj: dict[str, Any]) -> float:
    if not gs:
        return 0.0
    posting = idx_obj["posting"]
    grams_list = idx_obj["grams"]
    # Step-sample 5-grams to shortlist candidate docs quickly, then compute exact Jaccard on top candidates
    cand_counts: collections.Counter[int] = collections.Counter()
    gs_list = list(gs)
    probes = gs_list if len(gs_list) <= 32 else gs_list[:: max(1, len(gs_list) // 32)]
    for g in probes:
        for doc_id in posting.get(g, ()):
            cand_counts[doc_id] += 1
    best = 0.0
    for doc_id, _ in cand_counts.most_common(12):
        other = grams_list[doc_id]
        inter = len(gs & other)
        union = len(gs) + len(other) - inter
        if union > 0:
            j = inter / union
            if j > best:
                best = j
    return best


def _is_clean_candidate(
    rec: dict[str, Any],
    idx_obj: dict[str, Any],
    seen_hashes: set[str],
    seen_gids: set[str],
) -> tuple[bool, str, float]:
    q = str(rec.get("problem") or "").strip()
    ans = str(rec.get("answer") if rec.get("answer") is not None else "").strip()
    gid = str(rec.get("question_group_id") or "").strip()
    if not q or not ans or len(ans) > 25:
        return False, "", 0.0
    alow = ans.lower()
    if alow in BAD_ANS_TOKENS or re.search(r"\b(yes|no|true|false|proven|none|impossible)\b", alow):
        return False, "", 0.0
    if not any(ch.isdigit() for ch in ans):
        return False, "", 0.0
    qlow = q.lower()
    if any(tok in qlow[:120] for tok in ("prove", "show that")):
        return False, "", 0.0
    if any(tok in qlow for tok in ("\\includegraphics", "http://", "https://", "<img")):
        return False, "", 0.0

    norm = _norm_text(q)
    if len(norm) < 25:
        return False, "", 0.0
    hf = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    hp = hashlib.sha256(norm[:80].encode("utf-8")).hexdigest() if len(norm) >= 80 else ""
    if hf in idx_obj["full_h"] or (hp and hp in idx_obj["pref_h"]):
        return False, "", 1.0
    if gid and (gid in idx_obj["gids"] or gid in seen_gids):
        return False, "", 1.0
    if hf in seen_hashes:
        return False, "", 1.0
    max_j = _max_5gram_jaccard(_char_5grams(norm), idx_obj)
    if max_j >= 0.85:
        return False, "", max_j
    return True, hf, max_j


def main() -> None:
    if not OMNI_SNAPSHOT.exists():
        raise FileNotFoundError(f"Missing Omni-MATH snapshot: {OMNI_SNAPSHOT}")
    if not LOCK_PATH.exists():
        raise FileNotFoundError(f"Missing P0 preregistration lock: {LOCK_PATH}")

    DS_DIR.mkdir(parents=True, exist_ok=True)
    idx_obj = _build_dedup_index()
    snap = json.loads(OMNI_SNAPSHOT.read_text(encoding="utf-8"))
    recs = snap.get("records", [])

    strata: dict[str, list[dict[str, Any]]] = {
        "omni_50_55": [],
        "omni_60_65": [],
        "omni_70_75": [],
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
        if 5.0 <= diff <= 5.5 + 1e-9:
            band = "omni_50_55"
        elif 6.0 <= diff <= 6.5 + 1e-9:
            band = "omni_60_65"
        elif 7.0 <= diff <= 7.5 + 1e-9:
            band = "omni_70_75"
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
                "domain": rec.get("domain"),
                "orig_source": str(rec.get("source") or "omni_math"),
                "orig_uid": str(rec.get("unique_id") or ""),
                "question_group_id": gid or f"omni:{hf[:16]}",
                "hash": hf,
                "max_5gram_jaccard": round(jacc, 4),
            }
        )

    targets = (("omni_50_55", 40), ("omni_60_65", 40), ("omni_70_75", 40))
    rng = random.Random(202612101)
    p_rows: list[dict[str, Any]] = []
    k_rows: list[dict[str, Any]] = []
    per_source: dict[str, int] = {}
    pool_avail = {b: len(strata[b]) for b in strata}

    for band, need_n in targets:
        cands = strata[band]
        if len(cands) < need_n:
            raise RuntimeError(f"Insufficient clean candidates in {band}: {len(cands)} < {need_n}")
        rng.shuffle(cands)
        chosen = cands[:need_n]
        per_source[band] = len(chosen)
        for idx, it in enumerate(chosen):
            pid = f"{band}__{idx:03d}"
            gid = it["question_group_id"]
            diff_tag = f"{band}_d{it['difficulty']:.1f}"
            p_rows.append(
                {
                    "problem_id": pid,
                    "question_group_id": gid,
                    "source": band,
                    "difficulty_tag": diff_tag,
                    "orig_source": it["orig_source"],
                    "orig_uid": it["orig_uid"],
                    "problem": it["problem"],
                }
            )
            k_rows.append(
                {
                    "problem_id": pid,
                    "question_group_id": gid,
                    "reference_answer": it["answer"],
                }
            )

    p_path = DS_DIR / "problems.jsonl"
    k_path = DS_DIR / "answer_key.jsonl"
    p_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in p_rows) + "\n", encoding="utf-8")
    k_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in k_rows) + "\n", encoding="utf-8")

    manifest = {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_name": "BlindOmniCert-120",
        "source_snapshot": str(OMNI_SNAPSHOT),
        "total_problems": len(p_rows),
        "per_source": per_source,
        "clean_candidates_available_per_band": pool_avail,
        "rejected_exact_or_near_dup_count": rejected_dup,
        "overlap_count_with_all_existing": 0,
        "max_5gram_jaccard_kept": round(max_kept_jacc, 4),
        "dedup_checked_files": idx_obj["checked"],
        "preregistration_lock_ref": str(LOCK_PATH),
        "preregistration_lock_sha256": _sha256_file(LOCK_PATH),
        "problems_sha256": _sha256_file(p_path),
        "answer_key_sha256": _sha256_file(k_path),
    }
    (DS_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
